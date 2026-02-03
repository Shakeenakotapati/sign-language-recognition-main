print("INFO: Initializing System")

import copy
import csv
import time
import threading
import cv2 as cv
import mediapipe as mp
import pyttsx3
from gtts import gTTS
import os
import tempfile
import platform
from dotenv import load_dotenv
from wordfreq import zipf_frequency, top_n_list
from autocorrect import Speller
from googletrans import Translator

from slr.model.classifier import KeyPointClassifier
from slr.utils.args import get_args
from slr.utils.cvfpscalc import CvFpsCalc
from slr.utils.landmarks import draw_landmarks
from slr.utils.pre_process import calc_landmark_list, pre_process_landmark

# ---------------- LANGUAGE & TTS ----------------
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)

spell = Speller(lang='en')
common_words = top_n_list("en", n=5000)
translator = Translator()

# Choose language
LANGUAGE_CHOICES = {'1': 'en', '2': 'hi', '3': 'te'}
choice = input("Select output language:\n1: English\n2: Hindi\n3: Telugu\nEnter choice (1/2/3): ").strip()
LANGUAGE = LANGUAGE_CHOICES.get(choice, 'en')
print(f"Selected language: {LANGUAGE}")

def speak_async(text, lang=LANGUAGE):
    """Speak text asynchronously. English=pyttsx3, Others=gTTS."""
    def run():
        if lang == 'en':
            tts_engine.say(text)
            tts_engine.runAndWait()
        else:
            try:
                # Translate text if needed
                tts_text = text
                tts = gTTS(text=tts_text, lang=lang)
                with tempfile.NamedTemporaryFile(delete=True, suffix='.mp3') as fp:
                    tts.save(fp.name)
                    if platform.system() == "Windows":
                        os.system(f'start {fp.name}')
                    else:
                        os.system(f'mpg123 "{fp.name}"')
            except Exception as e:
                print("TTS Error:", e)

    threading.Thread(target=run, daemon=True).start()

# ---------------- SMART WORD PREDICTION ----------------
def smart_predict(word):
    word = word.lower()
    corrected = spell(word)

    if corrected in common_words:
        return corrected

    matches = [w for w in common_words if w.startswith(word)]
    if matches:
        matches.sort(key=lambda w: zipf_frequency(w, 'en'), reverse=True)
        return matches[0]

    return corrected

# ---------------- MAIN ----------------
def main():
    load_dotenv()
    args = get_args()

    cap = cv.VideoCapture(0)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=args.max_num_hands,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )

    classifier = KeyPointClassifier()

    with open("slr/model/label.csv", encoding="utf-8-sig") as f:
        labels = [row[0] for row in csv.reader(f)]

    cv_fps = CvFpsCalc(buffer_len=10)

    # ---------------- STATE ----------------
    sentence = ""
    current_word = ""
    last_detect = time.time()

    last_added_letter = ""
    stable_count = 0
    STABLE_REQUIRED = 15
    last_letter_time = 0
    LETTER_COOLDOWN = 2.2
    PAUSE_TIME = 3.2
    grammar_done = False

    BACKSPACE_COOLDOWN = 1.5
    last_backspace_time = 0
    confidence = 0.0

    print("INFO: System running")

    while True:
        fps = cv_fps.get()
        key = cv.waitKey(1) & 0xFF
        if key == 27:
            break

        success, frame = cap.read()
        if not success:
            continue

        frame = cv.flip(frame, 1)
        debug = copy.deepcopy(frame)

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True

        detected = ""

        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                lm = calc_landmark_list(debug, hand)
                pre = pre_process_landmark(lm)
                pred_id = classifier(pre)
                if 0 <= pred_id < len(labels):
                    detected = labels[pred_id]
                draw_landmarks(debug, lm)

        # -------- STABILITY CHECK --------
        if detected == last_added_letter:
            stable_count += 1
        else:
            stable_count = 0
            last_added_letter = detected

        confidence = min(100.0, stable_count * 7)
        now = time.time()

        # ================= BACKSPACE GESTURE =================
        if detected.lower() in ["backspace", "del", "delete"] and now - last_backspace_time > BACKSPACE_COOLDOWN:
            if current_word:
                current_word = current_word[:-1]
            elif sentence.strip():
                sentence = sentence.strip()[:-1]
            last_backspace_time = now
            continue

        # ================= LETTER ADD =================
        if (
            stable_count >= STABLE_REQUIRED
            and detected.isalpha()
            and now - last_letter_time > LETTER_COOLDOWN
        ):
            letter = detected.upper()
            current_word += letter
            print(f"Added Letter: {letter} ({confidence:.1f}%)")
            last_letter_time = now
            last_detect = now
            grammar_done = False
            stable_count = 0

        # ================= WORD COMMIT =================
        if current_word and now - last_detect > PAUSE_TIME:
            if len(current_word) >= 2:
                predicted = smart_predict(current_word)
                sentence += predicted + " "
                print(f"Word Added: {current_word} → {predicted}")
            current_word = ""

        # ================= FINAL GRAMMAR + TTS =================
        if sentence and not grammar_done and now - last_detect > PAUSE_TIME + 2:
            grammar_done = True
            final_sentence = sentence.strip().capitalize()
            # Translate if needed
            if LANGUAGE != 'en':
                try:
                    translated = translator.translate(final_sentence, dest=LANGUAGE).text
                except:
                    translated = final_sentence
            else:
                translated = final_sentence
            sentence = translated + " "
            print("Final Sentence:", translated)
            speak_async(translated)

        # ================= UI =================
        cv.putText(debug, f"Sentence: {sentence}", (10, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv.putText(debug, f"Word: {current_word}", (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv.putText(debug, f"Letter: {detected}", (10, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv.putText(debug, f"Confidence: {confidence:.1f}%",
                   (10, 120), cv.FONT_HERSHEY_SIMPLEX, 0.7,
                   (0, 200, 255), 2)

        cv.putText(debug, f"FPS: {fps:.1f}", (10, 150),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv.imshow("Sign Language Recognition", debug)

    cap.release()
    cv.destroyAllWindows()
    print("INFO: Bye")


if __name__ == "__main__":
    main()

