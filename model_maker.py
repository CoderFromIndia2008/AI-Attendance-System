from tensorflow.keras import layers
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
import streamlit as st
import utils

tools_dir = utils.tools_dir

class model:
    def load_dataset(self):
        self.train_ds = tf.keras.utils.image_dataset_from_directory(
          tools_dir / "dataset" / "Train",
          labels="inferred",
          label_mode="int",
          image_size=224,
          batch_size=32,
          ).cache().shuffle(1000).prefetch(2)#buffer_size=tf.data.AUTOTUNE)
        
        self.val_ds = tf.keras.utils.image_dataset_from_directory(
         tools_dir / "dataset" / "Test",
         labels="inferred", 
         label_mode="int",
         image_size=224,
         batch_size=32,
        ).cache().prefetch(2)#buffer_size=tf.data.AUTOTUNE)        

    def make_model(self):
        metadata, path = utils.getFile(type="meta")
        outputs = metadata.shape[0]
        base_model = tf.keras.applications.MobileNetV2(
          input_shape=(224, 224, 3),
          include_top=False,
          weights='imagenet')
        base_model.trainable = True
        
        self.model = tf.keras.Sequential([
            layers.Input(shape=(224,224,3)),
            layers.Rescaling(1./127.5, offset=-1),
            layers.RandomFlip("horizontal"),
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(1028, activation="relu"),
            layers.Dense(1028, activation="relu"),
            layers.Dense(1028, activation="relu"),
            layers.Dense(1028, activation="relu"),
            layers.Dense(outputs, activation="softmax")
        ])
        
        self.model.compile(
          optimizer="adam",
          loss="sparse_categorical_crossentropy",
          metrics=["accuracy"]
        )
        
        self.early_stopping = tf.keras.callbacks.EarlyStopping(
          monitor="val_loss",
          min_delta=0.001,
          patience=20,
          restore_best_weights=True,
          verbose=1
        )

    def train(self):
        self.history = self.model.fit(
          self.train_ds,
          validation_data=self.val_ds,
          epochs=70,
          batch_size=8,
          callbacks=[self.early_stopping],
          verbose=1
        )
        self.model.save(tools_dir / "models" / "hello_world.keras")

    
    def visualise(self, filepath=tools_dir / "model_loss_accuracy.png"):
        figure, axes = plt.subplots(1,2)
        axes[0].plot(self.history.history["loss"], label="Training Loss")
        axes[0].plot(self.history.history["val_loss"], label="Validation Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Model Loss")
        axes[0].legend(loc="lower left")
        axes[1].plot(self.history.history["accuracy"], label="Training Accuracy")
        axes[1].plot(self.history.history["val_accuracy"], label="Validation Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Model Accuracy")
        axes[1].legend(loc="lower left")
        plt.tight_layout()
        plt.show()
        plt.savefig(filepath)
        
    def save(self, name):
        self.model.save(tools_dir / "models" / f"{name}.keras")
        
        