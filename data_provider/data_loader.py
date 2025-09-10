import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from utils.timefeatures import time_features
import warnings
from utils.constants import Constants
from copy import deepcopy
warnings.filterwarnings('ignore')


class Dataset_DF(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='HaNoi.csv',
                 target='Dengue_fever_rates', scale=True, timeenc=0, freq='m'):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.group_data_path = args.group_data_path
        self.constants = Constants(args)
        self.__read_data__()

    def __impute_missing_value(self, city_data):
        """
        The data is missing in many places, for example, Dien Bien from 1997 to 2003 is missing data on diseases.
        This function will generate missing data as follows:
        If a month has no data, it will be filled in as follows:
        - For the first 12 months with missing data, set them to 0.
        - For months 13-24 with missing data, take the value from the same month in the previous year.
        - For months starting from the 24th month with missing data, take the minimum value of the same month from the two closest years.
        After processing, Dien Bien will be all set to 0 from 1997 to 2003.
        """
        for col in city_data.columns:
            if col == 'year_month':
                continue
            for index in range(len(city_data[col])):
                if np.isnan(city_data[col].iloc[index]):
                    if index < 12:
                        city_data[col].iloc[index] = 0
                    elif 12 <= index <= 24:
                        city_data[col].iloc[index] = city_data[col].iloc[index - 12]
                    else:
                        city_data[col].iloc[index] = min(city_data[col].iloc[index - 12],
                                                         city_data[col].iloc[index - 24])
        return city_data

    def __get_df_data(self, dataset_path, level_name_list):
        prov_df_data_list = []
        for prov in level_name_list:
            prov_data_path = str(prov) + '.csv'
            prov_df_raw = pd.read_csv(os.path.join(dataset_path, prov_data_path))

            cols = self.constants.climate_features_list
            prov_df_raw = prov_df_raw[['year_month'] + cols + [self.target]]
            prov_df_raw = self.__impute_missing_value(prov_df_raw)
            prov_df_data_list.append(prov_df_raw)

        df_example = prov_df_data_list[0]
        array_list = [df.iloc[:, 1:].values for df in prov_df_data_list]  # element shape: (240, num_cols)
        data_3d = np.stack(array_list, axis=1)  # shape: (240, num_provs, num_cols)
        return data_3d, df_example

    def __scale_process(self, target_scaler, data, border1s, border2s):
        """data shape: (Time, Node, Channel):
        scale data with channel-wise
        only inverse back target feature"""
        train_data = data[border1s[0]:border2s[0]]
        num_climate_feature = len(self.constants.climate_features_list)
        climate_train_data = train_data[:, :, :-1].reshape(-1, num_climate_feature)
        target_train_data = train_data[:, :, -1:].reshape(-1, 1)
        climate_scaler = MinMaxScaler()
        climate_scaler.fit(climate_train_data)
        target_scaler.fit(target_train_data)
        scaled_climate_data = climate_scaler.transform(data[:, :, :-1].reshape(-1, num_climate_feature))
        scaled_target_data = target_scaler.transform(data[:, :, -1:].reshape(-1, 1))
        scaled_data = np.column_stack((scaled_climate_data, scaled_target_data))
        scaled_data = scaled_data.reshape(data.shape)
        return scaled_data

    def __read_data__(self):
        self.target_scaler = MinMaxScaler()

        '''
        df_raw.columns: ['year_month', ...(other features), target feature]
        '''
        # province level
        prov_data, prov_df_example = self.__get_df_data(self.root_path, self.constants.provinces_list)
        # subarea level
        subarea_data, subarea_df_example = self.__get_df_data(self.group_data_path + 'subareas/', self.constants.subarea_level_list)
        # area level
        area_data, area_df_example = self.__get_df_data(self.group_data_path + 'areas/', self.constants.area_level_list)
        # final level
        final_level_data, final_level_df_example = self.__get_df_data(os.path.join(self.group_data_path), [self.constants.final_level_name])

        num_vali = 12 * 1  # 1 years for vali
        num_test = 12 * 3  # 3 years for test
        num_train = len(final_level_data) - num_vali - num_test
        border1s = [0, num_train - self.seq_len, len(final_level_data) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(final_level_data)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.scale:
            all_data = np.concatenate((prov_data, subarea_data, area_data), axis=-2)
            all_data = self.__scale_process(self.target_scaler, all_data, border1s, border2s)
            num_prov = len(self.constants.provinces_list)
            num_subarea = len(self.constants.subarea_level_list)
            num_area = len(self.constants.area_level_list)

            prov_data = all_data[:, :num_prov, :]
            subarea_data = all_data[:, num_prov: num_prov + num_subarea, :]
            area_data = all_data[:, num_prov + num_subarea: num_prov + num_subarea + num_area, :]
            final_level_data = all_data[:, -1:, :]

        df_stamp = final_level_df_example[['year_month']][border1:border2]
        df_stamp['year_month'] = pd.to_datetime(df_stamp.year_month)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.year_month.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.year_month.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.year_month.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.year_month.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['year_month'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['year_month'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.prov_data_x = prov_data[border1:border2]
        self.prov_data_y = prov_data[border1:border2]
        self.subarea_data_x = subarea_data[border1:border2]
        self.subarea_data_y = subarea_data[border1:border2]
        self.area_data_x = area_data[border1:border2]
        self.area_data_y = area_data[border1:border2]
        self.final_data_x = final_level_data[border1:border2]
        self.final_data_y = final_level_data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        prov_seq_x = self.prov_data_x[s_begin:s_end]
        prov_seq_y = self.prov_data_y[r_begin:r_end]
        subarea_seq_x = self.subarea_data_x[s_begin:s_end]
        subarea_seq_y = self.subarea_data_y[r_begin:r_end]
        area_seq_x = self.area_data_x[s_begin:s_end]
        area_seq_y = self.area_data_y[r_begin:r_end]
        final_seq_x = self.final_data_x[s_begin:s_end]
        final_seq_y = self.final_data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return (prov_seq_x, prov_seq_y, subarea_seq_x, subarea_seq_y, area_seq_x, area_seq_y, final_seq_x, final_seq_y,
                seq_x_mark, seq_y_mark)

    def __len__(self):
        return len(self.prov_data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        if self.scale:
            return self.target_scaler.inverse_transform(data)
        else:
            return data


class Dataset_US_covid(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='HaNoi.csv',
                 target='Dengue_fever_rates', scale=True, timeenc=0, freq='m'):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.group_data_path = args.group_data_path
        self.constants = Constants(args)
        self.__read_data__()

    def __get_df_data(self, dataset_path, level_name_list):
        prov_df_data_list = []
        for prov in level_name_list:
            prov_data_path = str(prov) + '.csv'
            prov_df_raw = pd.read_csv(os.path.join(dataset_path, prov_data_path))

            prov_df_raw = prov_df_raw[['year_month'] + [self.target]]
            prov_df_data_list.append(prov_df_raw)

        df_example = prov_df_data_list[0]
        array_list = [df.iloc[:, 1:].values for df in prov_df_data_list]  # element shape: (240, num_cols)
        data_3d = np.stack(array_list, axis=1)  # shape: (240, num_provs, num_cols)
        return data_3d, df_example

    def __scale_process(self, target_scaler, data, border1s, border2s):
        """data shape: (Time, Node, Channel):
        scale data with channel-wise
        only inverse back target feature"""
        train_data = data[border1s[0]:border2s[0]]
        target_train_data = train_data[:, :, :].reshape(-1, 1)
        target_scaler.fit(target_train_data)
        scaled_data = target_scaler.transform(data[:, :, :].reshape(-1, 1))
        scaled_data = scaled_data.reshape(data.shape)
        return scaled_data

    def __read_data__(self):
        self.target_scaler = MinMaxScaler()

        '''
        df_raw.columns: ['year_month', ...(other features), target feature]
        '''
        # province level
        prov_data, prov_df_example = self.__get_df_data(self.root_path, self.constants.provinces_list)
        # subarea level
        subarea_data, subarea_df_example = self.__get_df_data(self.group_data_path + 'subareas/', self.constants.subarea_level_list)
        # area level
        area_data, area_df_example = self.__get_df_data(self.group_data_path + 'areas/', self.constants.area_level_list)
        # final level
        final_level_data, final_level_df_example = self.__get_df_data(os.path.join(self.group_data_path), [self.constants.final_level_name])

        num_vali = 45
        num_test = 30
        num_train = len(final_level_data) - num_vali - num_test
        border1s = [0, num_train - self.seq_len, len(final_level_data) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(final_level_data)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.scale:
            all_data = np.concatenate((prov_data, subarea_data, area_data), axis=-2)
            all_data = self.__scale_process(self.target_scaler, all_data, border1s, border2s)
            num_prov = len(self.constants.provinces_list)
            num_subarea = len(self.constants.subarea_level_list)
            num_area = len(self.constants.area_level_list)

            prov_data = all_data[:, :num_prov, :]
            subarea_data = all_data[:, num_prov: num_prov + num_subarea, :]
            area_data = all_data[:, num_prov + num_subarea: num_prov + num_subarea + num_area, :]
            final_level_data = all_data[:, -1:, :]

        df_stamp = final_level_df_example[['year_month']][border1:border2]
        df_stamp['year_month'] = pd.to_datetime(df_stamp.year_month)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.year_month.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.year_month.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.year_month.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.year_month.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['year_month'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['year_month'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.prov_data_x = prov_data[border1:border2]
        self.prov_data_y = prov_data[border1:border2]
        self.subarea_data_x = subarea_data[border1:border2]
        self.subarea_data_y = subarea_data[border1:border2]
        self.area_data_x = area_data[border1:border2]
        self.area_data_y = area_data[border1:border2]
        self.final_data_x = final_level_data[border1:border2]
        self.final_data_y = final_level_data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        prov_seq_x = self.prov_data_x[s_begin:s_end]
        prov_seq_y = self.prov_data_y[r_begin:r_end]
        subarea_seq_x = self.subarea_data_x[s_begin:s_end]
        subarea_seq_y = self.subarea_data_y[r_begin:r_end]
        area_seq_x = self.area_data_x[s_begin:s_end]
        area_seq_y = self.area_data_y[r_begin:r_end]
        final_seq_x = self.final_data_x[s_begin:s_end]
        final_seq_y = self.final_data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return (prov_seq_x, prov_seq_y, subarea_seq_x, subarea_seq_y, area_seq_x, area_seq_y, final_seq_x, final_seq_y,
                seq_x_mark, seq_y_mark)

    def __len__(self):
        return len(self.prov_data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        if self.scale:
            return self.target_scaler.inverse_transform(data)
        else:
            return data


class Dataset_wiki(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='wiki.csv',
                 target='wiki', scale=True, timeenc=0, freq='m'):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.group_data_path = args.group_data_path
        self.constants = Constants(args)
        self.__read_data__()

    def __scale_process(self, target_scaler, data, border1s, border2s):
        """data shape: (Time, Node, Channel):
        scale data with channel-wise
        only inverse back target feature"""
        train_data = data[border1s[0]:border2s[0]]
        target_train_data = train_data.reshape(-1, 1)
        target_scaler.fit(target_train_data)
        scaled_target_data = target_scaler.transform(data.reshape(-1, 1))
        scaled_data = scaled_target_data.reshape(data.shape)
        return scaled_data

    def __read_data__(self):
        self.target_scaler = MinMaxScaler()

        '''
        df_raw.columns: ['year_month', ...(other features), target feature]
        '''
        level1_df = pd.read_csv(os.path.join(self.root_path, 'wiki.csv'))
        level2_df = pd.read_csv(os.path.join(self.root_path, 'level2.csv'))
        level3_df = pd.read_csv(os.path.join(self.root_path, 'level3.csv'))
        level4_df = pd.read_csv(os.path.join(self.root_path, 'level4.csv'))
        level1_data = level1_df.iloc[:, 1:].values
        level2_data = level2_df.iloc[:, 1:].values
        level3_data = level3_df.iloc[:, 1:].values
        level4_data = level4_df.iloc[:, 1:].values

        num_vali = 30
        num_test = 60
        num_train = len(level1_data) - num_vali - num_test
        border1s = [0, num_train - self.seq_len, len(level1_data) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(level1_data)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.scale:
            all_data = np.concatenate((level1_data, level2_data, level3_data, level4_data), axis=-1)
            all_data = self.__scale_process(self.target_scaler, all_data, border1s, border2s)

            num_level1 = level1_data.shape[1]
            num_level2 = level2_data.shape[1]
            num_level3 = level3_data.shape[1]
            num_level4 = level4_data.shape[1]

            level1_data = np.expand_dims(all_data[:, :num_level1], axis=-1)
            level2_data = np.expand_dims(all_data[:, num_level1: num_level1 + num_level2], axis=-1)
            level3_data = np.expand_dims(all_data[:, num_level1 + num_level2: num_level1 + num_level2 + num_level3], axis=-1)
            level4_data = np.expand_dims(all_data[:, num_level1 + num_level2 + num_level3: num_level1 + num_level2 + num_level3 + num_level4], axis=-1)

        level1_df = level1_df.rename(columns={'Unnamed: 0': 'year_month'})
        df_stamp = level1_df[['year_month']][border1:border2]
        df_stamp['year_month'] = pd.to_datetime(df_stamp['year_month'])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.year_month.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.year_month.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.year_month.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.year_month.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['year_month'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['year_month'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.prov_data_x = level1_data[border1:border2]
        self.prov_data_y = level1_data[border1:border2]
        self.subarea_data_x = level2_data[border1:border2]
        self.subarea_data_y = level2_data[border1:border2]
        self.area_data_x = level3_data[border1:border2]
        self.area_data_y = level3_data[border1:border2]
        self.final_data_x = level4_data[border1:border2]
        self.final_data_y = level4_data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        prov_seq_x = self.prov_data_x[s_begin:s_end]
        prov_seq_y = self.prov_data_y[r_begin:r_end]
        subarea_seq_x = self.subarea_data_x[s_begin:s_end]
        subarea_seq_y = self.subarea_data_y[r_begin:r_end]
        area_seq_x = self.area_data_x[s_begin:s_end]
        area_seq_y = self.area_data_y[r_begin:r_end]
        final_seq_x = self.final_data_x[s_begin:s_end]
        final_seq_y = self.final_data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return (prov_seq_x, prov_seq_y, subarea_seq_x, subarea_seq_y, area_seq_x, area_seq_y, final_seq_x, final_seq_y,
                seq_x_mark, seq_y_mark)

    def __len__(self):
        return len(self.prov_data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        if self.scale:
            return self.target_scaler.inverse_transform(data)
        else:
            return data