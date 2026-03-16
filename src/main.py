import numpy as np
import pandas as pd
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="train.csv", type=str)
parser.add_argument("--outname", default="train", type=str)
parser.add_argument("--epochs", default=5, type=int)
parser.add_argument("--lr", default=0.02, type=float)
parser.add_argument("--logfrq", default=20000, type=int)
parser.add_argument("--dim", default=70, type=int)

def sigmoid(x):
    return (1/(1+np.exp(-x)))

def NLL(w,x,t):
    if(t==0):
        return -np.log(1-sigmoid(np.dot(w,x)))
    else:
        return -np.log(sigmoid(np.dot(w,x)))

## Class for loading the .csv into single text as well as gathering some information about it.
class Dataset:
    def __init__(self,file_path_name,file_encoding="utf-8",strictness=5):
        
        file_data=pd.read_csv(file_path_name, encoding=file_encoding)
        self.data=[]
        
        for i in range(len(file_data)):
            self.data+=file_data["Title"].iloc[i].replace("\\", " " ).lower().split()
            self.data+=file_data["Description"].iloc[i].replace("\\", " " ).lower().split()
            
        words_tmp={}
        
        ind=0
        for word in self.data:
            if(word not in words_tmp):
                words_tmp[word]=1
            else:
                words_tmp[word]+=1


        filtered = [(word, count) for word, count in words_tmp.items() if count >= strictness]
        self.words = {word: i for i, (word, _) in enumerate(filtered)}
        self.word_counts = np.array([count for _, count in filtered], dtype=float)
        


    def get_data(self):
        return self.data

    def get_vocabulary(self):
        return self.words

    def get_counts(self):
        return self.word_counts

## Class for creating W2V embeddings.
class Word2Vec:
    def __init__(self,k=5, d=100):
        self.k=k
        self.training=[]
        self.data=[]
        self.d=d
        self.V=None
        self.Embedding=None
        self.probde=None
        self.vocubalary=None


    ## Function that creates positive pairs for training from given data.
    def load_data(self,data,vocab,counts,left=2,right=2, pr_scaling=3/4):   
        self.V=len(vocab)
        self.vocubalary=vocab
        self.probde=counts[:] ** pr_scaling
        self.probde*=1/np.sum(self.probde)
        self.data = []
        n=len(data)
        for i in range(n):
            if(data[i] not in vocab):
                continue
            for j in range(max(0,i-left),i):
                if(data[j] not in vocab):
                    continue
                self.data.append((vocab[data[i]],vocab[data[j]]))
            for j in range(i+1,min(i+right+1,n)):
                if(data[j] not in vocab):
                    continue
                self.data.append((vocab[data[i]],vocab[data[j]]))



    ## Training of W2V embedding using SGD. 
    def train(self,epochs,learning_rate,minimum_learning_rate=0.001,log_frequency=20000):
        E = np.random.uniform(size=(self.V,self.d), low=-0.1, high=0.1)
        W = np.random.uniform(size=(self.d,self.V), low=-0.1, high=0.1)
        n=len(self.data)
        rng = np.random.default_rng()
        logs=[]
        s=0
        ccc=0
        lr_current=learning_rate
        total_steps=epochs*n
        for epoch in range(epochs):
            permutation = np.random.permutation(n)
            for i in permutation:
                ccc+=1
                w,c=self.data[i]
                updates_W=[]
                updates_E=np.zeros(self.d)
                negs = rng.choice(len(self.probde), size=self.k, p=self.probde)
                for cont in negs:
                    s+=NLL(E[w,:],W[:,cont],0)
                    prediction=sigmoid(np.dot(E[w,:],W[:,cont]))
                    updates_W.append((cont,prediction*E[w,:]))
                    updates_E+=(prediction)*W[:,cont]

                prediction=sigmoid(np.dot(E[w,:],W[:,c]))
                updates_E+=(prediction-1)*W[:,c]
                updates_W.append((c,(prediction-1)*E[w,:]))
                s+=NLL(E[w,:],W[:,c],1)
                if(ccc%log_frequency==0):
                    logs.append(s/((self.k+1)*log_frequency))
                    s=0
                for l in range(self.k+1):
                    W[:,updates_W[l][0]]-=updates_W[l][1]*lr_current
                E[w,:]-=updates_E*lr_current
                lr_current=max(minimum_learning_rate,learning_rate*(1-ccc/total_steps))
                
        self.Embedding=E
        return logs


    ## Function that saves an embedding as well as the corresponding vocabulary into file.
    def write_embedding(self,dir_path,outputfile):
        np.save(os.path.join(dir_path,outputfile+"_embedding.npy"),self.Embedding)
        np.save(os.path.join(dir_path,outputfile+"vocabulary.npy"),self.vocubalary)

def main(args):
    file_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data=Dataset(os.path.join(file_path,"data",args.dataset),"utf-8")

    model=Word2Vec(d=args.dim)
    model.load_data(data.get_data(),data.get_vocabulary(),data.get_counts())
    logs=model.train(args.epochs,args.lr,log_frequency=args.logfrq)
    file=open(os.path.join(file_path,"logs","training_logs_for_"+args.dataset+"_"+str(args.dim)+ ".txt"),"w")
    for log in logs:
        file.write(str(log))
        file.write("\n")
    file.close()

    model.write_embedding(os.path.join(file_path,"data"),args.outname)

if __name__=="__main__":
    main_args = parser.parse_args()
    main(main_args)


