import numpy as np
import pandas as pd
import os


def sigmoid(x):
    return (1/(1+np.exp(-x)))

def NLL(w,x,t):
    return -sum([t[i]*np.log(sigmoid(np.dot(x[i],w)))+(1-t[i])*np.log(1-sigmoid(np.dot(x[i],w))) for i in range(len(t))])*(1/len(x))


class Dataset:
    def __init__(self,file_path_name,file_encoding="utf-8"):
        
        file_data=pd.read_csv(file_path_name, encoding=file_encoding)
        self.data=[]
        
        for i in range(len(file_data)):
            self.data+=file_data["Title"].iloc[i].replace("\\", " " ).split(" ")
            self.data+=file_data["Description"].iloc[i].replace("\\", " " ).split(" ")
            
        self.words={}
        ind=0
        for word in self.data:
            if(word not in self.words):
                self.words[word]=ind
                ind+=1


    def get_data(self):
        return self.data

    def get_vocabulary(self):
        return self.words


class Word2Vec:
    def __init__(self,context_window=5, k=5):
        self.k=k
        self.context=context_window
        self.training=[]
        self.train_data=[]
        self.train_target=[]

    def produce_training_set(self,data):
        pass

    def train(self,epochs,batch_size,learning_rate):
        generator = np.random.RandomState()

        data=np.c_[data, np.ones(data.shape[0])]

        weights = generator.uniform(size=self.train_data.shape[1], low=-0.1, high=0.1)

        for epoch in range(epochs):
            permutation = generator.permutation(self.train_data.shape[0])
            for j in range(0,self.train_data.shape[0],batch_size):
                g=0
                for i in permutation[j:j+batch_size]:
                    g+=(sigmoid(np.dot(self.train_data[i],weights))-self.train_target[i])*self.train_data[i]
                g=g*(1/batch_size)
                weights-= learning_rate * g

        

def main():
    file_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data=Dataset(os.path.join(file_path,"data","train.csv"),"utf-8")

if __name__=="__main__":
    main()


