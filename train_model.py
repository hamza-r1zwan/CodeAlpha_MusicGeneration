# train_model.py
import pickle
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

def prepare_sequences(notes, n_vocab, sequence_length=100):
    pitchnames = sorted(set(notes))
    note_to_int = {note: num for num, note in enumerate(pitchnames)}

    network_input  = []
    network_output = []

    for i in range(len(notes) - sequence_length):
        seq_in  = notes[i : i + sequence_length]
        seq_out = notes[i + sequence_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns     = len(network_input)
    network_input  = np.reshape(network_input, (n_patterns, sequence_length, 1))
    network_input  = network_input / float(n_vocab)
    network_output = to_categorical(network_output)

    return network_input, network_output

def create_model(network_input, n_vocab):
    model = Sequential([
        LSTM(256,
             input_shape=(network_input.shape[1], network_input.shape[2]),
             return_sequences=True),
        Dropout(0.3),
        LSTM(256, return_sequences=True),
        Dropout(0.3),
        LSTM(256),
        Dense(128),
        Dropout(0.3),
        Dense(n_vocab),
        Activation('softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    model.summary()
    return model

if __name__ == '__main__':
    print("Loading notes...")
    with open('data/notes', 'rb') as f:
        notes = pickle.load(f)

    n_vocab = len(set(notes))
    print(f"Vocabulary size: {n_vocab} unique notes\n")

    print("Preparing sequences...")
    network_input, network_output = prepare_sequences(notes, n_vocab)
    print(f"Training samples: {len(network_input)}\n")

    print("Building LSTM model...")
    model = create_model(network_input, n_vocab)

    checkpoint = ModelCheckpoint(
        'weights-best.h5',
        monitor='loss',
        verbose=1,
        save_best_only=True,
        mode='min'
    )

    print("\nTraining started... (this will take a while)\n")
    model.fit(
        network_input,
        network_output,
        epochs=50,
        batch_size=64,
        callbacks=[checkpoint]
    )
    print("\nTraining complete! Best weights saved to weights-best.h5")