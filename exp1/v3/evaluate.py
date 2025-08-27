import pandas as pd
import torch
import numpy as np
import shutil

class VideoClassification(torch.nn.Module):
    
    def __init__(self):

        super().__init__()

        self.bn0 = torch.nn.BatchNorm2d(num_features=3)
        self.conv1 = torch.nn.Conv2d(in_channels=3,
                                    out_channels=10,
                                    kernel_size=3,
                                    padding=1,
                                    stride=1)
        self.mxpool1 = torch.nn.MaxPool2d(kernel_size=(3,4),
                                          padding=0,
                                          stride=(3,4))
        self.r_mxpool1 = torch.nn.MaxPool2d(kernel_size=(60,80),
                                            stride = (60,80))
        self.bn1 = torch.nn.BatchNorm2d(num_features=10)
        self.conv2 = torch.nn.Conv2d(in_channels=10,
                                     out_channels=25,
                                     kernel_size=5,
                                     padding=2)
        self.mxpool2 = torch.nn.MaxPool2d(kernel_size=5,
                                          padding=0,
                                          stride=5)
        self.r_mxpool2 = torch.nn.MaxPool2d(kernel_size=40,
                                            stride = 40)
        self.bn2 = torch.nn.BatchNorm2d(num_features=25)
        self.conv3 = torch.nn.Conv2d(in_channels=25,
                                     out_channels=50,
                                     kernel_size=7,
                                     padding=3,
                                     stride=1)
        self.mxpool3 = torch.nn.MaxPool2d(kernel_size=8,
                                          stride=8)
        self.layer1 = torch.nn.LayerNorm(normalized_shape=460)
        self.linear1 = torch.nn.Linear(in_features=460,
                                       out_features=100)
        self.lstm1 = torch.nn.LSTM(input_size=100,
                                   hidden_size=100,
                                   num_layers=1,
                                   batch_first=True)
        self.lstm2 = torch.nn.LSTM(input_size=100,
                                   hidden_size=100,
                                   num_layers=1,
                                   batch_first=True)
        self.layer2 = torch.nn.LayerNorm(normalized_shape=200)
        self.linear2 = torch.nn.Linear(200, 11)
        self.relu = torch.nn.ReLU()
        self.soft = torch.nn.Softmax(dim=-1)

    def forward(self, X, batch, seq_len):

        x = X.reshape(X.shape[0]*X.shape[1], X.shape[2], X.shape[3], X.shape[4])
        x = self.bn0(x)
        x = self.relu(self.conv1(x))
        r_x1 = self.r_mxpool1(x)
        x = self.mxpool1(x)
        x = self.bn1(x)
        x = self.relu(self.conv2(x))
        r_x2 = self.r_mxpool2(x)
        x = self.mxpool2(x)
        x = self.bn2(x)
        x = self.relu(self.conv3(x))
        x = self.mxpool3(x)
        r_x1 = r_x1.reshape(r_x1.shape[0], r_x1.shape[1]*r_x1.shape[2]*r_x1.shape[3])
        r_x2 = r_x2.reshape(r_x2.shape[0], r_x2.shape[1]*r_x2.shape[2]*r_x2.shape[3])
        x = x.reshape(x.shape[0], x.shape[1]*x.shape[2]*x.shape[3])
        x = torch.cat([r_x1, r_x2, x], dim=-1)
        x = self.layer1(x)
        x = self.relu(self.linear1(x))

        x = x.reshape(2*batch, seq_len, x.shape[-1])

        short_x = x[:batch].reshape(batch, seq_len, x.shape[-1])
        long_x = x[batch:].reshape(batch, seq_len, x.shape[-1])

        short_x, _, = self.lstm1(short_x)
        long_x, _, = self.lstm2(long_x)

        concat_x = torch.cat((short_x[:,-1,:], long_x[:,-1,:]), dim=-1)

        norm_x = self.layer2(concat_x)
        outputs = self.soft(self.linear2(norm_x))
        
        return outputs
    
# ///////////////////////////////////////////////////////////////////////////

def split_video(np_arr, frame_num):

    X_arr = np.transpose(np_arr, (0, 3, 1, 2))
    frame_cnt = X_arr.shape[0]

    short_inds = np.random.randint(0, 50, size=frame_num)
    long_inds = np.random.randint(0, frame_cnt-1, size = frame_num)

    short_X = X_arr[short_inds]
    long_X = X_arr[long_inds]

    return short_X, long_X




# ///////////////////////////////////////////////////////////////////////////

def get_X_Y(batch, ind, files_df):

    short_arr_list = []
    long_arr_list = []
    y_list = []

    for i in range(ind, ind+batch):

        file_pth = files_df.iloc[i, -2]
        y_list.append(torch.tensor(files_df.iloc[i, -1]))

        np_arr = np.load(file_pth)

        short_arr, long_arr = split_video(np_arr, 25)

        short_arr_list.append(short_arr)
        long_arr_list.append(long_arr)

    short_batch_arr = np.stack(short_arr_list, axis=0)
    long_batch_arr = np.stack(long_arr_list, axis=0)

    X_arr = np.concat([short_batch_arr, long_batch_arr], axis=0)

    batch_X_tens = torch.from_numpy(X_arr).float()
    batch_Y_tens = torch.stack(y_list, dim = 0).long()

    return batch_X_tens, batch_Y_tens

# //////////////////////////////////////////////////////////////////////

def getAccuracy(pred_list, test_df):

    targ_list = test_df['class_index']
    pred_size = len(pred_list)

    hits = 0

    for i in range(pred_size):

        if int(targ_list[i]) == pred_list[i]:

            hits += 1

    acc = hits/pred_size

    print(acc)

    loss_df = pd.read_csv('exp1/v3/loss.csv')

    epoch_cnt = len(loss_df)/176

    del loss_df

    text = str(epoch_cnt) + '\t' + str(acc) + '\n'

    with open('exp1/v3/acc.txt', 'a') as f:

        f.write(text)

    return acc

# //////////////////////////////////////////////////////////////////////

def evaluate(batch=5, frame_amt=25):

    vid_model = VideoClassification()

    vid_model.load_state_dict(torch.load('exp1/v3/checkpoint.pth', weights_only=True)['model'])
    vid_model.eval()

    test_df = pd.read_csv('dataset/UCF101/UCF-101/testing_set.csv')

    batches = len(test_df)//batch

    pred_list = []

    with torch.no_grad():

        for i in range(batches):

            X,_ = get_X_Y(batch, i*batch, test_df)
            outputs = vid_model(X, batch, frame_amt)

            preds = torch.argmax(outputs, dim=-1)

            for pred in preds:

                pred_list.append(pred.item())

    pred_df = pd.DataFrame(data=pred_list, columns=['predictions'])
    pred_df.to_csv('exp1/v3/predictions.csv', index=False)

    return pred_list, test_df

# //////////////////////////////////////////////////////////////////////////////////////////////

def judge(curr_acc):

    acc_list = []

    with open('exp1/v3/acc.txt', 'r') as f:

        lines = f.readlines()

        for line in lines:

            acc = float(line.strip().split()[-1])

            acc_list.append(acc)

    
    if curr_acc >= max(acc_list):

        shutil.copy('exp1/v3/checkpoint.pth', 'exp1/v3/checkpoint_best.pth')

        print('updated')

    else:

        print('staying')

# /////////////////////////////////////////////////////////



