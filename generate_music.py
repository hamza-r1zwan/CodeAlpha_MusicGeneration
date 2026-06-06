import pickle
import random
import numpy as np
from music21 import instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation

SEQUENCE_LENGTH = 100
NUM_NOTES = 500

def prepare_sequences(notes, pitchnames, n_vocab):
    note_to_int = {n: i for i, n in enumerate(pitchnames)}
    network_input = []
    for i in range(len(notes) - SEQUENCE_LENGTH):
        seq_in = notes[i : i + SEQUENCE_LENGTH]
        network_input.append([note_to_int[n] for n in seq_in])
    network_input = np.array(network_input)
    network_input = np.reshape(network_input, (len(network_input), SEQUENCE_LENGTH, 1))
    network_input = network_input / float(n_vocab)
    return network_input

def load_model(n_vocab, network_input):
    model = Sequential([
        LSTM(256, input_shape=(SEQUENCE_LENGTH, 1), return_sequences=True),
        Dropout(0.3),
        LSTM(256, return_sequences=True),
        Dropout(0.3),
        LSTM(256),
        Dense(128),
        Dropout(0.3),
        Dense(n_vocab),
        Activation('softmax')
    ])
    model.load_weights('weights-best.h5')
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    return model

def generate_notes(model, network_input, pitchnames, n_vocab):
    int_to_note = {i: n for i, n in enumerate(pitchnames)}
    start = random.randint(0, len(network_input) - 1)
    pattern = network_input[start].flatten().tolist()
    output = []

    print("Generating " + str(NUM_NOTES) + " notes...")
    for i in range(NUM_NOTES):
        pred_input = np.reshape(pattern[-SEQUENCE_LENGTH:], (1, SEQUENCE_LENGTH, 1))
        prediction = model.predict(pred_input, verbose=0)
        index = np.argmax(prediction)
        output.append(int_to_note[index])
        pattern.append(index / float(n_vocab))

        if (i + 1) % 50 == 0:
            print("  " + str(i+1) + "/" + str(NUM_NOTES) + " notes generated...")

    return output

def create_midi(prediction_output, filename="generated_music.mid"):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if '.' in pattern or pattern.isdigit():
            chord_notes = []
            for n in pattern.split('.'):
                new_note = note.Note(int(n))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=filename)
    print("Music saved as: " + filename)

with open('data/notes', 'rb') as f:
    notes = pickle.load(f)

pitchnames = sorted(set(notes))
n_vocab = len(pitchnames)
network_input = prepare_sequences(notes, pitchnames, n_vocab)
model = load_model(n_vocab, network_input)
prediction_output = generate_notes(model, network_input, pitchnames, n_vocab)
create_midi(prediction_output)