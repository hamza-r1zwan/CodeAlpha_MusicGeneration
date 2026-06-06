import glob
import pickle
import os
from music21 import converter, instrument, note, chord

def get_notes():
    notes = []
    midi_files = glob.glob("midi_songs/*.mid")
    
    if not midi_files:
        print("No MIDI files found!")
        return []

    for file in midi_files:
        print("Parsing: " + file)
        try:
            midi = converter.parse(file)
            try:
                parts = instrument.partitionByInstrument(midi)
                notes_to_parse = parts.parts[0].recurse()
            except:
                notes_to_parse = midi.flat.notes

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))

        except Exception as e:
            print("Skipping file due to error: " + str(e))

    os.makedirs('data', exist_ok=True)
    
    with open('data/notes', 'wb') as filepath:
        pickle.dump(notes, filepath)

    print("Done! Total notes: " + str(len(notes)))
    print("Unique notes: " + str(len(set(notes))))
    return notes

notes = get_notes()