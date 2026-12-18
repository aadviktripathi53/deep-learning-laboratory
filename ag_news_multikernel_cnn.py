# Program 11: AG News multi-kernel 1D CNN, mean-pooling baseline and character-word fusion ablation
# Install: python -m pip install -r requirements.txt
# Run: python 11_ag_news_multikernel_cnn.py
import tensorflow as tf, tensorflow_datasets as tfds, matplotlib.pyplot as plt
from tensorflow.keras import layers, Model
tf.keras.utils.set_random_seed(42)
MAX_WORDS, MAX_LEN, MAX_CHARS, BATCH, EPOCHS, EMBED = 30000, 120, 100, 128, 5, 128

def load_data():
    (tr, te), _ = tfds.load("ag_news_subset", split=["train","test"], as_supervised=True, with_info=True)
    def collect(ds):
        xs, ys = [], []
        for x,y in tfds.as_numpy(ds): xs.append(x.decode("utf-8")); ys.append(int(y))
        return xs, ys
    return collect(tr), collect(te)

def vectorizers(texts):
    w=layers.TextVectorization(max_tokens=MAX_WORDS, output_mode="int", output_sequence_length=MAX_LEN)
    w.adapt(tf.data.Dataset.from_tensor_slices(texts).batch(1024))
    c=layers.TextVectorization(max_tokens=MAX_CHARS, output_mode="int",
        output_sequence_length=MAX_LEN*4, standardize=None, split="character")
    c.adapt(tf.data.Dataset.from_tensor_slices(texts).batch(1024))
    return w,c

def dataset(texts, labels, w, c, fusion=False, shuffle=False):
    x={"word_input":w(tf.constant(texts))}
    if fusion: x["char_input"]=c(tf.constant(texts))
    ds=tf.data.Dataset.from_tensor_slices((x,tf.constant(labels,dtype=tf.int32)))
    if shuffle: ds=ds.shuffle(min(len(texts),20000),seed=42)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

def mean_model():
    i=layers.Input((MAX_LEN,),name="word_input")
    x=layers.Embedding(MAX_WORDS,EMBED,mask_zero=True)(i)
    x=layers.GlobalAveragePooling1D()(x)
    x=layers.Dense(128,activation="relu")(x); x=layers.Dropout(.3)(x)
    return Model(i,layers.Dense(4,activation="softmax")(x),name="mean_pool_baseline")

def cnn_model():
    i=layers.Input((MAX_LEN,),name="word_input"); e=layers.Embedding(MAX_WORDS,EMBED)(i)
    branches=[]
    for k in (3,4,5):
        z=layers.Conv1D(128,k,padding="same",activation="relu")(e)
        branches.append(layers.GlobalMaxPooling1D()(z))
    x=layers.Concatenate()(branches); x=layers.Dropout(.4)(x)
    x=layers.Dense(128,activation="relu")(x)
    return Model(i,layers.Dense(4,activation="softmax")(x),name="multi_kernel_cnn")

def fusion_model():
    wi=layers.Input((MAX_LEN,),name="word_input"); ci=layers.Input((MAX_LEN*4,),name="char_input")
    we=layers.Embedding(MAX_WORDS,EMBED)(wi); wb=[]
    for k in (3,4,5):
        wb.append(layers.GlobalMaxPooling1D()(layers.Conv1D(128,k,padding="same",activation="relu")(we)))
    word=layers.Concatenate()(wb)
    ce=layers.Embedding(MAX_CHARS,32)(ci)
    char=layers.GlobalMaxPooling1D()(layers.Conv1D(64,5,padding="same",activation="relu")(ce))
    # Student extension: fuse character-level spelling features with word-level semantics.
    x=layers.Concatenate()([word,char]); x=layers.Dense(160,activation="relu")(x); x=layers.Dropout(.4)(x)
    return Model({"word_input":wi,"char_input":ci},layers.Dense(4,activation="softmax")(x),name="char_word_fusion")

def main():
    (xt,yt),(xv,yv)=load_data(); print("AG News:",len(xt),"train,",len(xv),"test")
    w,c=vectorizers(xt)
    tr=dataset(xt,yt,w,c,shuffle=True); te=dataset(xv,yv,w,c)
    trf=dataset(xt,yt,w,c,True,True); tef=dataset(xv,yv,w,c,True)
    runs=[
      ("Mean-pooled embedding",mean_model(),tr,te),
      ("Multi-kernel 1D CNN",cnn_model(),tr,te),
      ("CNN + character-word fusion",fusion_model(),trf,tef)]
    scores=[]; histories={}
    for name,m,a,b in runs:
        print("\\nTraining",name)
        m.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
        h=m.fit(a,validation_data=b,epochs=EPOCHS)
        loss,acc=m.evaluate(b,verbose=0); scores.append(acc); histories[name]=h.history
        print("Test loss:",round(float(loss),4),"accuracy:",round(float(acc),4))
    print("\\nABLATION (test accuracy)")
    for (name,_,_,_),acc in zip(runs,scores): print(f"{name}: {acc:.4f}")
    print(f"CNN gain over mean pooling: {(scores[1]-scores[0])*100:+.2f} percentage points")
    print(f"Character-fusion contribution over CNN: {(scores[2]-scores[1])*100:+.2f} percentage points")
    plt.figure(figsize=(9,5)); plt.bar(["Mean pool","Multi-kernel CNN","CNN + char-word"],scores)
    plt.ylabel("Test accuracy"); plt.title("AG News ablation study"); plt.tight_layout()
    plt.savefig("ag_news_ablation.png",dpi=150); plt.show()
    plt.figure(figsize=(9,5))
    for n,h in histories.items(): plt.plot(h["val_accuracy"],label=n)
    plt.xlabel("Epoch"); plt.ylabel("Test/validation accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig("ag_news_accuracy_curves.png",dpi=150); plt.show()
if __name__=="__main__": main()
