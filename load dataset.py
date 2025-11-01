import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import matplotlib.pyplot as plt

#1，创建数据集
#使用Dataset的语法有点类似于前面提到的torch.nn.Module
#继承Dataset需要重写init，getitem，len这三个函数
#这三个函数的作用分别是加载数据集，获得数据索引对应的值，获取数据总量
class DiabetesDataset(Dataset):
    #这里加上的filepath就是你下载的数据集所在的位置
    #这里不需要向上级继承他们的初始化函数
    def __init__(self,filepath):
        #在读取数据之后xy就是一个二维的矩阵了
        #因为我们这里的数据是一个二维表格，每一行是一个样本
        #每一列代表一个特征（最后一列是标签）
        xy = np.loadtxt(filepath,delimiter = ',',dtype = np.float32)
        #所以这里shape[0]表示行数，[1]表示列数,只要获取[0]的值就可以得到一共有多少个样本
        self.len = xy.shape[0]
        #这里就相当于上一章开头定义的x矩阵和y矩阵了
        #只不过这里定义了一个数据集的类并且把这个确定x和y放在了初始化里面
        self.x_data = torch.from_numpy(xy[:,:-1])
        self.y_data = torch.from_numpy(xy[:,[-1]])

    def __getitem__(self,index):
        return self.x_data[index],self.y_data[index]
    
    def __len__(self):
        return self.len
    
dataset = DiabetesDataset('diabetes.csv')
#创建数据加载器，其作用有将数据打乱并且打包成mini-batch的功能
#DataLoader在打包的过程中会在每个batch中不断调用dataset这个类中的getitem函数
# 然后自动堆叠成：
# inputs = [x1, x2, ..., x32]  -> 形状 [32, 8]
# labels = [y1, y2, ..., y32]  -> 形状 [32, 1]
#inputs和labels就是它最后的输出
train_loader = DataLoader(dataset = dataset,batch_size = 32,shuffle = True,num_workers = 0)

#2，创建模型
class Model(torch.nn.Module):
    def __init__(self):
        super(Model,self).__init__()
        #构建神经网络层
        self.linear1 = torch.nn.Linear(8,6)
        self.linear2 = torch.nn.Linear(6,4)
        self.linear3 = torch.nn.Linear(4,1)
        self.sigmoid = torch.nn.Sigmoid()
    
    def forward(self,x):
        x = self.sigmoid(self.linear1(x))
        x = self.sigmoid(self.linear2(x))
        y_pred = self.sigmoid(self.linear3(x))
        return y_pred
    
model = Model()

#3,创建损失函数和优化器
critertion = torch.nn.BCELoss(reduction= 'mean')
optimizer = torch.optim.SGD(model.parameters(),lr = 0.01)

#4，构建训练
#使用数据集时防止报错前面要加上这么一行
epoch_list = []
loss_list = []
if __name__ == '__main__':
    for epoch in range(1000):
        #因为每次在一个epoch里面列表加入的loss实际上是最后一个batch计算出来的loss
        #而在每个epoch中最后的那个batch都是随机的所以如果不取平均值的话是很难看出训练的成效的
        #所以在这里手动引入了平均loss的方法来可视化模型训练的成果
        loss_sum = 0
        loss_index = 0
        #这里enumerate的作用是给前面得到的batch提供index，方便下面对index进行操作
        #但是enumerate只能返回索引和元组，所以还要在下面再对数据进行解包
        for i,data in enumerate(train_loader,0):
            #对数据进行解包操作
            inputs,labels = data
            y_pred = model(inputs)
            loss = critertion(y_pred,labels)
            loss_sum += loss
            loss_index += 1
            print(epoch,i,loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        epoch_list.append(epoch)
        loss_list.append(loss_sum.item()/loss_index)

plt.plot(epoch_list,loss_list)
plt.ylabel('loss')
plt.xlabel('epoch')
plt.show()
    
        