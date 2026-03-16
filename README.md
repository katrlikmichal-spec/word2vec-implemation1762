# word2vec-implemation1762
Pure NumPy implemenationt of word2vec training.


The src/main.py containts the implementation. One can call it with arguments:
- dataset - name of the target dataset, should be csv with columns "Titles" and "Description". \\\\ will be viewed as spaces. It has the be in the data directory. base value "train.csv"
- outname - name that will be part of the output file with the embedding and vocabulary. Output will be in embeddings directory. base value "train"
- epochs - Number of epochs of SGD. base value 5
- lr - learnign rate used in SGD. It linearly decreases during training. base value 0.02 
- logfrq - says after how man steps a log is made. logs can be found in logs directory.  base value 20000
- dim - the dimension of the vectors of embedding the program constructs. base value 70 