import unittest
import wave

from emote_audio import CUE_NAMES, FRAME_BYTES, GAP_FRAMES, RATE, SOUND_DIR, EmoteAudio


class EmoteAudioTests(unittest.TestCase):
    def setUp(self):
        self.audio = EmoteAudio()
        self.audio._stream = object()  # PCM-Callback ohne Audiogerät testen.
        self.cue = b"\x01\x00"
        self.other_cue = b"\x02\x00"
        self.speech = b"\x03\x00"
        self.audio._sounds = {"happy": self.cue, "curious": self.other_cue, "wake": self.cue}

    def render(self, frames=1):
        return self.audio._render(frames, delay=0)

    def test_availability_tracks_open_output(self):
        mixer = EmoteAudio()
        self.assertFalse(mixer.available)
        mixer._stream = object()
        self.assertTrue(mixer.available)
        mixer._stream = None
        self.assertFalse(mixer.available)

    def test_face_change_plays_once_and_respects_gap(self):
        self.audio.face("happy")
        self.assertEqual(self.render(), self.cue)
        self.audio.face("happy")
        self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
        self.assertEqual(self.render(), bytes(FRAME_BYTES))
        self.audio.face("curious")
        self.assertEqual(self.render(), self.other_cue)

    def test_speech_waits_for_cue_and_cue_waits_for_speech(self):
        self.audio.face("happy")
        self.assertEqual(self.render(), self.cue)
        self.audio.speech(self.speech * 2)
        self.audio.face("curious")
        self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
        self.assertEqual(self.render(), self.speech)
        self.assertEqual(self.render(), self.speech)
        self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
        self.assertEqual(self.render(), self.other_cue)

    def test_obsolete_cue_and_interrupted_speech_are_discarded(self):
        self.audio.speech(self.speech)
        self.audio.face("happy")
        self.audio.face("idle")
        self.audio.interrupt()
        self.assertEqual(self.render(), bytes(FRAME_BYTES))

    def test_wake_precedes_first_reply(self):
        self.audio.wake("listening")
        self.audio.speech(self.speech)
        self.assertEqual(self.render(), self.cue)
        self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
        self.assertEqual(self.render(), self.speech)

    def test_manual_action_wakes_once_then_plays_its_own_cue_after_the_gap(self):
        self.audio._sounds["picking"] = self.other_cue
        self.audio.face("sleepy")
        self.audio.face("picking")
        self.assertEqual(self.render(), self.cue)
        self.audio.face("picking")
        self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
        self.assertEqual(self.render(), self.other_cue)
        self.audio.face("picking")
        self.assertEqual(self.render(GAP_FRAMES + 1), bytes((GAP_FRAMES + 1) * FRAME_BYTES))

    def test_sleepy_voice_wake_uses_its_signature_once_in_either_thread_order(self):
        self.audio._sounds["surprised"] = self.other_cue
        for clip in ("surprised", "listening"):
            for first, second in ((self.audio.face, self.audio.wake), (self.audio.wake, self.audio.face)):
                with self.subTest(clip=clip, first=first.__name__):
                    self.audio.face("sleepy")
                    first(clip)
                    self.assertEqual(self.render(), self.cue)
                    if first == self.audio.wake:
                        self.audio.face("sleepy")  # vor dem Sprachstart abgelesenes Bild
                    second(clip)
                    self.audio.speech(self.speech)
                    self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
                    self.assertEqual(self.render(), self.speech)
                    self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
                    self.assertEqual(self.render(), bytes(FRAME_BYTES))

    def test_wake_only_on_leaving_sleep_and_never_while_previewing(self):
        self.audio.face("idle")
        self.assertEqual(self.render(), bytes(FRAME_BYTES))
        self.audio.face("listening")
        self.audio.face("idle")
        self.assertEqual(self.render(), bytes(FRAME_BYTES))
        self.audio.face("sleepy")
        self.audio.face("idle")
        self.assertEqual(self.render(), self.cue)
        self.audio.face("sleepy", preview=True)
        self.audio.face("curious", preview=True)
        self.assertEqual(self.render(GAP_FRAMES), bytes(GAP_FRAMES * FRAME_BYTES))
        self.assertEqual(self.render(), self.other_cue)

    def test_preview_plays_each_shipped_cue_with_a_half_second_gap(self):
        clips = []
        for name in CUE_NAMES:
            with self.subTest(name=name), wave.open(str(SOUND_DIR / f"{name}.wav"), "rb") as wav:
                self.assertEqual((wav.getframerate(), wav.getsampwidth(), wav.getnchannels()),
                                 (RATE, FRAME_BYTES, 1))
                clips.append(wav.readframes(wav.getnframes()))
        with wave.open(str(SOUND_DIR / "preview.wav"), "rb") as preview:
            self.assertEqual(preview.readframes(preview.getnframes()),
                             bytes(GAP_FRAMES * FRAME_BYTES).join(clips))
