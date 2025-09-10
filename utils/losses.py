# This source code is provided for the purposes of scientific reproducibility
# under the following limited license from Element AI Inc. The code is an
# implementation of the N-BEATS model (Oreshkin et al., N-BEATS: Neural basis
# expansion analysis for interpretable time series forecasting,
# https://arxiv.org/abs/1905.10437). The copyright to the source code is
# licensed under the Creative Commons - Attribution-NonCommercial 4.0
# International license (CC BY-NC 4.0):
# https://creativecommons.org/licenses/by-nc/4.0/.  Any commercial use (whether
# for the benefit of third parties or internally in production) requires an
# explicit license. The subject-matter of the N-BEATS model and associated
# materials are the property of Element AI Inc. and may be subject to patent
# protection. No license to patents is granted hereunder (whether express or
# implied). Copyright © 2020 Element AI Inc. All rights reserved.

"""
Loss functions for PyTorch.
"""

import torch
import torch as t
import torch.nn as nn
import numpy as np
import pdb
from torch.autograd import Function
from numba import njit
from torch import Tensor
from typing import Tuple


def divide_no_nan(a, b):
    """
    a/b where the resulted NaN or Inf are replaced by 0.
    """
    result = a / b
    result[result != result] = .0
    result[result == np.inf] = .0
    return result


class mape_loss(nn.Module):
    def __init__(self):
        super(mape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MAPE loss as defined in: https://en.wikipedia.org/wiki/Mean_absolute_percentage_error

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        weights = divide_no_nan(mask, target)
        return t.mean(t.abs((forecast - target) * weights))


class smape_loss(nn.Module):
    def __init__(self):
        super(smape_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        sMAPE loss as defined in https://robjhyndman.com/hyndsight/smape/ (Makridakis 1993)

        :param forecast: Forecast values. Shape: batch, time
        :param target: Target values. Shape: batch, time
        :param mask: 0/1 mask. Shape: batch, time
        :return: Loss value
        """
        return 200 * t.mean(divide_no_nan(t.abs(forecast - target),
                                          t.abs(forecast.data) + t.abs(target.data)) * mask)


class mase_loss(nn.Module):
    def __init__(self):
        super(mase_loss, self).__init__()

    def forward(self, insample: t.Tensor, freq: int,
                forecast: t.Tensor, target: t.Tensor, mask: t.Tensor) -> t.float:
        """
        MASE loss as defined in "Scaled Errors" https://robjhyndman.com/papers/mase.pdf

        :param insample: Insample values. Shape: batch, time_i
        :param freq: Frequency value
        :param forecast: Forecast values. Shape: batch, time_o
        :param target: Target values. Shape: batch, time_o
        :param mask: 0/1 mask. Shape: batch, time_o
        :return: Loss value
        """
        masep = t.mean(t.abs(insample[:, freq:] - insample[:, :-freq]), dim=1)
        masked_masep_inv = divide_no_nan(mask, masep[:, None])
        return t.mean(t.abs(target - forecast) * masked_masep_inv)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class dilate_loss(torch.nn.Module):
    def __init__(self, alpha: float, gamma: float = 0.01, reduction: str = "mean") -> None:
        """
        Batch-DILATE loss function, a batchwise extension of https://github.com/vincent-leguen/DILATE

        :param alpha: Weight of shape component of the loss versus the temporal component.
        :type alpha: float
        :param gamma: Weight of softmax component of DTW.
        :type gamma: float
        """
        super(dilate_loss, self).__init__()
        assert 0 <= alpha <= 1
        assert 0 <= gamma <= 1
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor):
        """
        Pass through the loss function with input tensor (the prediction) and the target tensor.

        :param input: prediction, shape should be (batch, channels, num_timesteps_outputs). If the input does not match
            the target's shape, it will be broadcasted to it (if possible).
        :type input: torch.Tensor
        :param target: target with same shape as prediction.
        :type target: torch.Tensor
        :return: total_loss, shape_loss, temporal_loss, with first dimensions being the batch and second the channel
        :rtype: tuple
        """
        assert input.device == target.device, f"Device for input and target must be the same, but found {input.device} " \
                                              f"and {target.device}."

        assert input.shape == target.shape, f"Input shape ({input.shape}) and " \
                                            f"target shape ({target.shape}) must match exactly!"
        input = input.permute(0, 2, 1)
        target = target.permute(0, 2, 1)
        batch_size, N_channel, N_output = input.shape
        print(0)
        D = pairwise_distances_with_channels_and_batches(
            target[:, :, :].reshape(batch_size * N_channel, N_output, 1).double(),
            input[:, :, :].reshape(batch_size * N_channel, N_output, 1).double()
        )
        print(1)
        D = D.reshape(batch_size, N_channel, N_output, N_output)

        softdtw_batch = SoftDTWBatch.apply
        loss_shape = softdtw_batch(D, self.gamma)
        print(2)
        path_dtw = PathDTWBatch.apply
        path = path_dtw(D, self.gamma)
        print(3)
        Omega = pairwise_distances(torch.arange(1, N_output + 1).view(N_output, 1)).to(target.device)
        print(4)
        Omega = Omega.repeat(N_channel, 1, 1)
        loss_temporal = torch.sum(path * Omega, dim=(2, 3)) / (N_output * N_output)
        print(5)
        if self.reduction == "mean":
            loss_shape = torch.mean(loss_shape, dim=(0, 1))
            loss_temporal = torch.mean(loss_temporal, dim=(0, 1))
        elif self.reduction == "sum":
            loss_shape = torch.sum(loss_shape, dim=(0, 1))
            loss_temporal = torch.sum(loss_temporal, dim=(0, 1))
        print(6)
        loss = self.alpha * loss_shape + (1 - self.alpha) * loss_temporal

        return loss

@njit(cache=True)
def numba_apply_along_axis(func1d, axis, arr):
    """ credits to @joelrich : https://github.com/joelrich """
    assert arr.ndim == 2
    assert axis in [0, 1]
    if axis == 0:
        result = np.zeros(arr.shape[1])
        for i in range(len(result)):
            result[i] = func1d(arr[:, i])
    else:
        result = np.zeros(arr.shape[0])
        for i in range(len(result)):
            result[i] = func1d(arr[i, :])
    return result


@njit(cache=True)
def numba_max_along_axis(array, axis):
    return numba_apply_along_axis(np.max, axis, array)


@njit(cache=True)
def numba_sum_along_axis(array, axis):
    return numba_apply_along_axis(np.sum, axis, array)


@njit(cache=True)
def numba_softmax(x, gamma):
    max_x = numba_max_along_axis(x, 1).reshape(-1, 1)
    exp_x = np.exp((x - max_x) / gamma)
    Z = numba_sum_along_axis(exp_x, 1).reshape(-1, 1)
    return gamma * np.log(Z.reshape(-1)) + max_x.reshape(-1), exp_x / Z


@njit(cache=True)
def numba_min(x, gamma):
    min_x, argmax_x = numba_softmax(-x, gamma)
    return -min_x, argmax_x


@njit(cache=True)
def numba_max_hessian_product(p, z, gamma):
    b, c, _ = p.shape
    interm_sum = numba_sum_along_axis((p * z).reshape(-1, 3), 1)
    sum_recalculated = p * interm_sum.reshape(b, c, 1)
    return (p * z - sum_recalculated) / gamma


@njit(cache=True)
def numba_min_hessian_product(p, z, gamma):
    return -numba_max_hessian_product(p, z, gamma)


@njit(cache=True)
def dtw_grad(theta, gamma):
    b = theta.shape[0]
    c = theta.shape[1]
    m = theta.shape[2]
    n = theta.shape[3]

    V = np.zeros((b, c, m + 1, n + 1), dtype=np.float32)
    V[:, :, :, 0] = 1e10
    V[:, :, 0, :] = 1e10
    V[:, :, 0, 0] = 0

    Q = np.zeros((b, c, m + 2, n + 2, 3), dtype=np.float32)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            interm_v = np.zeros((b, c, 3), dtype=np.float32)
            interm_v[:, :, 0] = V[:, :, i, j - 1]
            interm_v[:, :, 1] = V[:, :, i - 1, j - 1]
            interm_v[:, :, 2] = V[:, :, i - 1, j]

            # here we use temporary intermediate variables because of numba reshape assignment inside loop has
            # array unification issues.
            # see https://github.com/numba/numba/issues/3931
            interm_v_reshaped = interm_v.reshape((b * c, 3))
            v, out = numba_min(interm_v_reshaped, gamma)
            v_reshaped = v.reshape((b, c))
            out_reshaped = out.reshape((b, c, 3))
            Q[:, :, i, j] = out_reshaped
            V[:, :, i, j] = theta[:, :, i - 1, j - 1] + v_reshaped

    E2 = np.zeros((b, c, m + 2, n + 2), dtype=np.float32)
    E2[:, :, m + 1, :] = 0
    E2[:, :, :, n + 1] = 0
    E2[:, :, m + 1, n + 1] = 1

    Q[:, :, m + 1, n + 1] = 1
    Q2 = Q[:, :, ::-1, ::-1, :]
    E3 = E2[:, :, ::-1, ::-1]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            E3[:, :, i, j] = Q2[:, :, i, j - 1, 0] * E3[:, :, i, j - 1] + \
                             Q2[:, :, i - 1, j - 1, 1] * E3[:, :, i - 1, j - 1] + \
                             Q2[:, :, i - 1, j, 2] * E3[:, :, i - 1, j]

    E4 = E3[:, :, ::-1, ::-1]
    return V[:, :, m, n], E4[:, :, 1:m + 1, 1:n + 1], Q, E4


@njit(cache=True)
def dtw_hessian_prod(theta, Z, Q, E, gamma):
    b, num_ch, m, n = Z.shape

    V_dot = np.zeros((b, num_ch, m + 1, n + 1), dtype=np.float32)
    V_dot[:, :, 0, 0] = 0

    Q_dot = np.zeros((b, num_ch, m + 2, n + 2, 3), dtype=np.float32)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            V_dot[:, :, i, j] = Z[:, :, i - 1, j - 1] + \
                                Q[:, :, i, j, 0] * V_dot[:, :, i, j - 1] + \
                                Q[:, :, i, j, 1] * V_dot[:, :, i - 1, j - 1] + \
                                Q[:, :, i, j, 2] * V_dot[:, :, i - 1, j]

            v = np.zeros((b, num_ch, 3))
            v[:, :, 0] = V_dot[:, :, i, j - 1]
            v[:, :, 1] = V_dot[:, :, i - 1, j - 1]
            v[:, :, 2] = V_dot[:, :, i - 1, j]

            Q_dot[:, :, i, j] = numba_min_hessian_product(Q[:, :, i, j], v, gamma)

    E2_dot = np.zeros((b, num_ch, m + 2, n + 2), dtype=np.float32)

    Q2 = Q[:, :, ::-1, ::-1, :]
    E2 = E[:, :, ::-1, ::-1]
    Q2_dot = Q_dot[:, :, ::-1, ::-1, :]
    E3_dot = E2_dot[:, :, ::-1, ::-1]
    for i in range(1, n + 1):  # TODO Only constant step size of 1 is supported for prange
        for j in range(1, m + 1):
            E3_dot[:, :, i, j] = Q2_dot[:, :, i, j - 1, 0] * E2[:, :, i, j - 1] + \
                                 Q2[:, :, i, j - 1, 0] * E3_dot[:, :, i, j - 1] + \
                                 Q2_dot[:, :, i - 1, j - 1, 1] * E2[:, :, i - 1, j - 1] + \
                                 Q2[:, :, i - 1, j - 1, 1] * E3_dot[:, :, i - 1, j - 1] + \
                                 Q2_dot[:, :, i - 1, j, 2] * E2[:, :, i - 1, j] + \
                                 Q2[:, :, i - 1, j, 2] * E3_dot[:, :, i - 1, j]
    E4_dot = E3_dot[:, :, ::-1, ::-1]

    return V_dot[:, :, m, n], E4_dot[:, :, 1:m + 1, 1:n + 1]


class PathDTWBatch(Function):
    @staticmethod
    def forward(ctx, D, gamma):
        batch_size, num_channels, N, N = D.shape
        device = D.device
        D_cpu = D.detach().cpu().numpy()
        gamma_gpu = torch.FloatTensor([gamma]).to(device)

        grad_gpu = torch.zeros((batch_size, num_channels, N, N)).to(device)
        Q_gpu = torch.zeros((batch_size, num_channels, N + 2, N + 2, 3)).to(device)
        E_gpu = torch.zeros((batch_size, num_channels, N + 2, N + 2)).to(device)

        _, grad_cpu_k, Q_cpu_k, E_cpu_k = dtw_grad(D_cpu[:, :, :, :].astype(np.float32),
                                                   gamma)

        grad_gpu[:, :, :] = torch.FloatTensor(grad_cpu_k).to(device)
        Q_gpu[:, :, :, :] = torch.FloatTensor(Q_cpu_k).to(device)
        E_gpu[:, :, :] = torch.FloatTensor(E_cpu_k).to(device)
        ctx.save_for_backward(grad_gpu, D, Q_gpu, E_gpu, gamma_gpu)

        return grad_gpu

    @staticmethod
    def backward(ctx, grad_output):
        device = grad_output.device
        grad_gpu, D_gpu, Q_gpu, E_gpu, gamma = ctx.saved_tensors
        D_cpu = D_gpu.detach().cpu().numpy()
        Q_cpu = Q_gpu.detach().cpu().numpy()

        E_cpu = E_gpu.detach().cpu().numpy()
        gamma = gamma.detach().cpu().numpy()[0]

        Z = grad_output.detach().cpu().numpy()

        batch_size, num_channels, N, N = D_cpu.shape
        Hessian = torch.zeros((batch_size, num_channels, N, N)).to(device)

        _, hess_k = dtw_hessian_prod(D_cpu[:, :, :, :].astype(np.float32),
                                     Z.astype(np.float32),
                                     Q_cpu[:, :, :, :, :].astype(np.float32),
                                     E_cpu[:, :, :, :].astype(np.float32),
                                     gamma)

        Hessian[:, :, :, :] = torch.FloatTensor(hess_k).to(device)

        return Hessian, None

def pairwise_distances(x, y=None):
    x_norm = (x ** 2).sum(1).view(-1, 1)
    if y is not None:
        y_t = torch.transpose(y, 0, 1)
        y_norm = (y ** 2).sum(1).view(1, -1)
    else:
        y_t = torch.transpose(x, 0, 1)
        y_norm = x_norm.view(1, -1)

    dist = x_norm + y_norm - 2.0 * torch.mm(x, y_t)
    return torch.clamp(dist, 0.0, float('inf'))


def pairwise_distances_with_channels_and_batches(x, y=None):
    batch_size = x.shape[0]
    N_output = x.shape[1]
    x_norm = (x ** 2).sum(2).view(batch_size, -1, 1)
    if y is not None:
        y_t = torch.transpose(y, 1, 2)
        y_norm = (y ** 2).sum(2).view(batch_size, 1, -1)

    dist = x_norm + y_norm - 2.0 * torch.bmm(x.view(batch_size, N_output, 1),
                                             y_t.contiguous().view(batch_size, 1, N_output)).view(batch_size, N_output,
                                                                                                  N_output)

    return torch.clamp(dist, 0.0, float('inf'))


@njit(cache=True)
def compute_softdtw_batch_channel(D, gamma):
    batch_size = D.shape[0]
    num_channels = D.shape[1]
    N = D.shape[2]
    M = D.shape[3]
    R = np.zeros((batch_size, num_channels, N + 2, M + 2), dtype=np.float32) + 1e8
    R[:, :, 0, 0] = 0
    for j in range(1, M + 1):
        for i in range(1, N + 1):
            r0 = -R[:, :, i - 1, j - 1] / gamma
            r1 = -R[:, :, i - 1, j] / gamma
            r2 = -R[:, :, i, j - 1] / gamma
            rmax = np.maximum(np.maximum(r0, r1), r2)
            rsum = np.exp(r0 - rmax) + np.exp(r1 - rmax) + np.exp(r2 - rmax)
            softmin = - gamma * (np.log(rsum) + rmax)
            R[:, :, i, j] = D[:, :, i - 1, j - 1] + softmin

    return R


@njit(cache=True)
def compute_softdtw_backward_batch_channel(D_, R, gamma):
    B = D_.shape[0]
    C = D_.shape[1]
    N = D_.shape[2]
    M = D_.shape[3]
    D = np.zeros((B, C, N + 2, M + 2), dtype=np.float32)
    E = np.zeros((B, C, N + 2, M + 2), dtype=np.float32)

    D[:, :, 1:N + 1, 1:M + 1] = D_
    E[:, :, -1, -1] = 1
    R[:, :, :, -1] = -1e8
    R[:, :, -1, :] = -1e8
    R[:, :, -1, -1] = R[:, :, -2, -2]

    R2 = R[:, :, ::-1, ::-1]
    D2 = D[:, :, ::-1, ::-1]
    E2 = E[:, :, ::-1, ::-1]
    for j in range(1, M + 1):
        for i in range(1, N + 1):
            a0 = (R2[:, :, i - 1, j] - R2[:, :, i, j] - D2[:, :, i - 1, j]) / gamma
            b0 = (R2[:, :, i, j - 1] - R2[:, :, i, j] - D2[:, :, i, j - 1]) / gamma
            c0 = (R2[:, :, i - 1, j - 1] - R2[:, :, i, j] - D2[:, :, i - 1, j - 1]) / gamma
            a = np.exp(a0)
            b = np.exp(b0)
            c = np.exp(c0)
            E2[:, :, i, j] = E2[:, :, i - 1, j] * a + E2[:, :, i, j - 1] * b + E2[:, :, i - 1, j - 1] * c

    E3 = E2[:, :, ::-1, ::-1]

    return E3[:, :, 1:N + 1, 1:M + 1]


class SoftDTWBatch(Function):
    @staticmethod
    def forward(ctx, D, gamma=1.0):
        dev = D.device
        gamma = torch.FloatTensor([gamma]).to(dev)
        D_ = D.detach().cpu().numpy()
        g_ = gamma.item()

        R = torch.FloatTensor(compute_softdtw_batch_channel(D_[:, :, :, :].astype(np.float32),
                                                            g_)).to(dev)

        total_loss = R[:, :, -2, -2]
        ctx.save_for_backward(D, R, gamma)
        return total_loss

    @staticmethod
    def backward(ctx, grad_output):
        """ accepts ctx as first arg, then as many outputs forward() returned.
        Each argument is the gradient wrt the given output; each returned value should be the gradient wrt the corresponding input
        """

        dev = grad_output.device
        D, R, gamma = ctx.saved_tensors
        batch_size, num_channels, N, N = D.shape
        D_ = D.detach().cpu().numpy()
        R_ = R.detach().cpu().numpy()
        g_ = gamma.item()

        E = compute_softdtw_backward_batch_channel(D_[:, :, :, :].astype(np.float32),
                                                   R_[:, :, :, :].astype(np.float32),
                                                   g_)

        E = torch.FloatTensor(E).to(dev)

        out = torch.einsum("bc, bcxy-> bcxy", grad_output, E)

        return out, None