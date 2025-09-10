import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import ptwt, pywt

class MRDWT:
    def __init__(self, args):
        self.args = args

    def wave_dec(self, input):
        coeffs_dict = {'pred': input, 'final_project': input, 'cA0': input, 'weighted_out': input}
        if self.args.wavelets_level > 0:
            for i in range(1, self.args.wavelets_level + 1):
                coeffs_dict[f'cA{i}'], coeffs_dict[f'cD{i}'] = ptwt.wavedec(coeffs_dict[f'cA{i - 1}'],
                                                                            pywt.Wavelet("haar"), level=1, axis=1)
        return coeffs_dict

    def dwt_dec_from_cA(self, input_cA, target_co, output_dict):
        """
        input_cA: ['cA1', 'cA2', 'cA3', ...]
        target_co: ['cA1', 'cD1', 'cA2', 'cD2', ...]
        """
        assert input_cA[:-1] == 'cA', 'input_cA must be cA'
        input_level = int(input_cA[2])
        target_level = int(target_co[2])
        assert input_level < target_level, 'input_level must less than target_level'
        w_level = target_level - input_level
        coeffs = ptwt.wavedec(output_dict[input_cA], pywt.Wavelet("haar"), level=w_level, axis=1)
        if target_co[:-1] == 'cA':
            correct = coeffs[0]
        elif target_co[:-1] == 'cD':
            correct = coeffs[1]
        else:
            raise NotImplementedError
        assert correct.shape == output_dict[target_co].shape
        return correct

    def dwt_rec_from_cA(self, input_cA, target_cA, output_dict):
        """
        input_cA: ['cA1', 'cA2', 'cA3', ...]
        target_co: ['out', cA1', 'cA2', ...]
        """
        assert input_cA[:-1] == 'cA', 'input_cA must be cA'
        assert target_cA[:-1] == 'cA' or target_cA == 'out', 'target_cA must be cA or out'

        if input_cA == 'cA0':
            if self.args.use_cA0:
                return output_dict[input_cA]
            else:
                raise ValueError('you set use cA0 as output type but you did not set use_cA0.')

        if target_cA[:-1] == 'cA':
            input_level = int(input_cA[2])
            target_level = int(target_cA[2])
            assert input_level > target_level, 'input_level must greater than target_level'
            w_level = input_level - target_level
            coeffs = [output_dict['cD' + str(input_level - i)] for i in range(w_level)]
            coeffs.insert(0, output_dict[input_cA])
            # print(input_cA, target_cA)
            # print(['cD' + str(w_level - i) for i in range(w_level)])
            out = ptwt.waverec(coeffs, pywt.Wavelet("haar"), axis=1)
            assert out.shape == output_dict[target_cA].shape
        elif target_cA == 'out':
            w_level = int(input_cA[2])
            coeffs = [output_dict['cD' + str(w_level - i)] for i in range(w_level)]
            coeffs.insert(0, output_dict[input_cA])  # first always is cA, coeffs should be: [cA, cDs]
            # print(input_cA, target_cA)
            # print(['cD' + str(w_level - i) for i in range(w_level)])
            out = ptwt.waverec(coeffs, pywt.Wavelet("haar"), axis=1)
        else:
            raise NotImplementedError
        return out


    def output_based_on_output_type(self, output_type, output_dict):
        if output_type[:-1] == 'cA':
            assert int(output_type[2]) <= self.args.wavelets_level
            pred = self.dwt_rec_from_cA(output_type, 'out', output_dict)
        elif output_type in ['final_project', 'weighted_out']:
            pred = output_dict[output_type]
        elif output_type == 'avg':
            # average
            pred_list = []
            for level in range(1, self.args.wavelets_level + 1):
                cA = 'cA' + str(level)
                pred = self.dwt_rec_from_cA(cA, 'out', output_dict)
                pred_list.append(pred)
            if self.args.use_cA0:
                pred_list.append(output_dict['cA0'])
            sum_tensor = torch.stack(pred_list).sum(dim=0)
            pred = sum_tensor / len(pred_list)
        else:
            raise NotImplementedError
        return pred

    def classifi_down(self, input_cA, target_co, output_dict):
        assert input_cA[:-1] == 'cA', 'input_cA must be cA'
        input_level = int(input_cA[2])
        target_level = int(target_co[2])
        assert input_level < target_level, 'input_level must less than target_level'
        w_level = target_level - input_level
        coeffs = ptwt.wavedec(output_dict[input_cA], pywt.Wavelet("haar"), level=w_level, axis=1)
        if target_co[:-1] == 'cA':
            correct = coeffs[0]
        elif target_co[:-1] == 'cD':
            correct = coeffs[1]
        else:
            raise NotImplementedError
        assert correct.shape == output_dict[target_co].shape
        return

    def classifi_up(self):
        return


class LearnableWeightedPrediction(nn.Module):
    def __init__(self, configs, model_name, len_factor_dict):
        super(LearnableWeightedPrediction, self).__init__()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.configs = configs
        self.task_name = configs.task_name
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.output_len = configs.pred_len
        if self.task_name == 'imputation':
            self.output_len = configs.seq_len
        if self.task_name == 'anomaly_detection':
            self.output_len = configs.seq_len
        if self.task_name == 'classification':
            pass
        co_name_list = []
        pred_name_list = []
        seq_len_dict = {}
        pred_len_dict = {}
        for co_name in model_name:
            if co_name[:-1] == 'cA' or co_name[:-1] == 'cD':
                co_name_list.append(co_name)
                seq_len_dict[co_name] = math.ceil(configs.seq_len / len_factor_dict[co_name])
                pred_len_dict[co_name] = math.ceil(self.output_len / len_factor_dict[co_name])
            if co_name[:-1] == 'cA':
                pred_name_list.append(co_name)

        num_pred = len(pred_name_list)
        self.weights = nn.Parameter(torch.ones(num_pred, device=self.device))

    def fusion(self, output_dict):
        B, _, N = output_dict['cA1'].shape
        pred_dict = {}
        for cA in output_dict.keys():
            if cA[:-1] == 'cA':
                pred_dict[cA] = MRDWT(self.configs).dwt_rec_from_cA(cA, 'out', output_dict)

        out = torch.zeros(B, self.output_len, N, device=self.device)
        inputs = torch.stack([pred_dict[pred_name] for pred_name in sorted(pred_dict.keys()) if pred_name[:-1] == 'cA'],
                             dim=0)
        w_sm = F.softmax(self.weights, dim=0)
        for i, pred in enumerate(inputs):
            # pred = self.pred_linear[i](pred.permute(0, 2, 1)).permute(0, 2, 1)
            out += pred[:, -self.output_len:, :] * w_sm[i]
        return out

    def forward(self, x_co_dict, output_dict):
        out = self.fusion(output_dict)
        return out


class ConcatProjection(nn.Module):
    def __init__(self, configs, model_name, len_factor_dict):
        super(ConcatProjection, self).__init__()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.configs = configs
        if configs.use_cA0:
            num_pred = configs.wavelets_level + 1
        else:
            num_pred = configs.wavelets_level
        self.project = nn.Linear(num_pred * configs.pred_len, configs.pred_len)

    def fusion(self, output_cat):
        out = self.project(output_cat.permute(0, 2, 1)).permute(0, 2, 1)
        return out

    def forward(self, output_cat):
        out = self.fusion(output_cat)
        return out