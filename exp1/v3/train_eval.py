from train import *
from evaluate import *
import torch
import os

def go(learning_rate, iter_num = 1):

    for i in range(1, iter_num+1):

        print(f'Iteration {i}')
        print('----------------------')

        if (os.path.exists('exp1/v3/checkpoint.pth')):

            index = int(torch.load('exp1/v3/checkpoint.pth')['index'])

            train(learning_rate=learning_rate, continue_bool=1, index = index)
            pred_list, test_df = evaluate()
            curr_acc = getAccuracy(pred_list, test_df)
            judge(curr_acc)

        else:

            train(learning_rate=learning_rate)
            pred_list, test_df = evaluate()
            getAccuracy(pred_list, test_df)

if __name__ == '__main__':

    torch.manual_seed(1990)

    go(.0001, 2)  