# Load and Preprocess Data

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Create a data generator with rescaling and validation split
datagen = ImageDataGenerator(
    rescale=1./255,           # normalize pixel values
    validation_split=0.2,     # 20% for validation
    rotation_range=10,        # slight rotation
    zoom_range=0.1,           # slight zoom
    horizontal_flip=True      # flip for augmentation
)

# Load training images
train_data = datagen.flow_from_directory(
    'dataset/',               # path to your dataset
    target_size=(224, 224),   # resize images
    batch_size=32,
    class_mode='binary',      # 0 or 1
    subset='training'
)

# Load validation images
val_data = datagen.flow_from_directory(
    'dataset/',
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)
