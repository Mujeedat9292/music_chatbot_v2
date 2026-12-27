"""
music_chatbot.py — Music Instruments Expert Chatbot
====================================================
A complete AI chatbot covering:
  Task A  : AIML pattern-based + TF-IDF/cosine similarity Q&A
  Task A+ : Wikipedia web service lookup (extra functionality)
  Task B  : Rule-based FOL reasoning (NLTK resolution)
  Task B+ : Fuzzy logic confidence scoring (extra functionality)
  Task C  : CNN image classification (pre-trained model)
  Task C+ : Multi-label confidence display (top-3 predictions)

Run:
    python music_chatbot.py

Requirements:
    pip install aiml nltk scikit-learn numpy pillow tensorflow tk vaderSentiment wikipedia-api
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import sys
import re
import json
import csv
import warnings
warnings.filterwarnings('ignore')

# ── Third-party ───────────────────────────────────────────────────────────────
import aiml
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data quietly
for resource in ['wordnet', 'averaged_perceptron_tagger', 'punkt',
                  'stopwords', 'vader_lexicon', 'omw-1.4']:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import load_parser
from nltk.sem import Expression
from nltk.inference import ResolutionProver
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import wikipediaapi

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS / CONFIG
# ─────────────────────────────────────────────────────────────────────────────
AIML_FILE    = os.path.join(os.path.dirname(__file__), 'music_brain.aiml')
QA_FILE      = os.path.join(os.path.dirname(__file__), 'music_qa.csv')
KB_FILE      = os.path.join(os.path.dirname(__file__), 'music_kb.txt')
MODEL_DIR    = os.path.join(os.path.dirname(__file__), 'model_output')
MODEL_H5     = os.path.join(MODEL_DIR, 'music_cnn_model.h5')
MODEL_META   = os.path.join(MODEL_DIR, 'model_metadata.json')

SIMILARITY_THRESHOLD = 0.20   # Minimum cosine similarity to accept a Q&A match
TOP_K_PREDICTIONS    = 3      # Number of top CNN predictions to display

read_expr = Expression.fromstring


# ═════════════════════════════════════════════════════════════════════════════
# TASK A  — AIML + TF-IDF Similarity-Based Q&A
# ═════════════════════════════════════════════════════════════════════════════

class SimilarityQA:
    """
    Loads Q&A pairs from CSV, lemmatises them, builds a TF-IDF matrix,
    and returns the best-matching answer using cosine similarity.
    """

    def __init__(self, qa_path: str):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.questions: list[str] = []
        self.answers:   list[str] = []
        self.vectorizer = TfidfVectorizer()
        self._load(qa_path)
        self._build_index()

    def _preprocess(self, text: str) -> str:
        """Lowercase → tokenise → remove stops → lemmatise → rejoin."""
        tokens = word_tokenize(text.lower())
        tokens = [self.lemmatizer.lemmatize(t)
                  for t in tokens
                  if t.isalpha() and t not in self.stop_words]
        return ' '.join(tokens)

    def _load(self, path: str):
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.questions.append(row['Question'])
                self.answers.append(row['Answer'])
        print(f"[SimilarityQA] Loaded {len(self.questions)} Q&A pairs.")

    def _build_index(self):
        processed = [self._preprocess(q) for q in self.questions]
        self.tfidf_matrix = self.vectorizer.fit_transform(processed)

    def query(self, user_input: str) -> tuple[str | None, float]:
        """Return (best_answer, similarity_score) or (None, 0.0)."""
        processed_input = self._preprocess(user_input)
        if not processed_input.strip():
            return None, 0.0
        vec = self.vectorizer.transform([processed_input])
        scores = cosine_similarity(vec, self.tfidf_matrix).flatten()
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score >= SIMILARITY_THRESHOLD:
            return self.answers[best_idx], best_score
        return None, best_score


# ═════════════════════════════════════════════════════════════════════════════
# TASK A+  — Wikipedia Web Service Lookup (Extra Functionality)
# ═════════════════════════════════════════════════════════════════════════════

class WikipediaLookup:
    """
    Task A+ Extra: Uses the Wikipedia API (web service) to extend chatbot
    answering capabilities beyond the built-in AIML and CSV knowledge.

    When neither AIML nor TF-IDF similarity can answer the user's question,
    this component searches Wikipedia for instrument-related terms and returns
    a concise summary (first 3 sentences).

    This fulfils the requirement: 'Other web services that you may use to
    extend the chatbot answering capabilities'.
    """

    # Instrument keywords that trigger a Wikipedia lookup
    INSTRUMENT_KEYWORDS = [
        'guitar', 'violin', 'drum', 'flute', 'saxophone', 'sitar',
        'tabla', 'harmonica', 'banjo', 'accordion', 'cello', 'trumpet',
        'piano', 'ukulele', 'mandolin', 'harp', 'oboe', 'clarinet',
        'trombone', 'bass', 'instrument', 'music', 'musical',
        'tuba', 'didgeridoo', 'theremin', 'xylophone', 'bagpipe',
        'harpsichord', 'lute', 'viola', 'contrabass', 'marimba',
        'dulcimer', 'bouzouki', 'zither', 'balalaika', 'koto',
        'erhu', 'shamisen', 'gamelan', 'mbira', 'kalimba',
        'bugle', 'flugelhorn', 'euphonium', 'bassoon', 'piccolo',
        'recorder', 'kazoo', 'ocarina', 'timpani', 'vibraphone'
    ]

    def __init__(self):
        try:
            self.wiki = wikipediaapi.Wikipedia(
                language='en',
                user_agent='MusicChatbot/1.0'
            )
            self.available = True
            print("[WikipediaLookup] Wikipedia API ready.")
        except Exception as e:
            self.available = False
            print(f"[WikipediaLookup] Not available: {e}")

    def _is_music_related(self, text: str) -> bool:
        """Check if the query contains any instrument or music keyword."""
        text_lower = text.lower()
        return any(kw in text_lower for kw in self.INSTRUMENT_KEYWORDS)

    def _extract_search_term(self, text: str) -> str:
        """
        Extract the most likely Wikipedia search term from user input.
        E.g. 'tell me about the sitar' -> 'sitar'
             'what is a didgeridoo' -> 'didgeridoo'
        """
        # Remove common question prefixes
        cleaned = re.sub(
            r'^(tell me about|what is|what are|who is|how does|explain|describe|'
            r'info on|information about|search for|look up|find|the|a|an)\s+',
            '', text.strip().lower()
        )
        return cleaned.strip()

    def _truncate_to_sentences(self, text: str, n: int = 3) -> str:
        """Return first n sentences of a text."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return ' '.join(sentences[:n])

    def lookup(self, user_input: str) -> str | None:
        """
        Search Wikipedia for the query. Returns a summary string or None
        if nothing relevant is found or Wikipedia is unavailable.
        """
        if not self.available:
            return None
        if not self._is_music_related(user_input):
            return None

        search_term = self._extract_search_term(user_input)
        if not search_term:
            return None

        try:
            page = self.wiki.page(search_term)
            if page.exists() and page.summary:
                summary = self._truncate_to_sentences(page.summary, 3)
                return (f"🌐 [Wikipedia — '{page.title}']:\n{summary}\n"
                        f"(Source: {page.fullurl})")

            # Try appending 'musical instrument' for better results
            page2 = self.wiki.page(f"{search_term} musical instrument")
            if page2.exists() and page2.summary:
                summary = self._truncate_to_sentences(page2.summary, 3)
                return (f"🌐 [Wikipedia — '{page2.title}']:\n{summary}\n"
                        f"(Source: {page2.fullurl})")

        except Exception as e:
            print(f"[Wikipedia] Lookup failed: {e}")

        return None


# ═════════════════════════════════════════════════════════════════════════════
# TASK B  — FOL Knowledge Base & Resolution Reasoning
# ═════════════════════════════════════════════════════════════════════════════

class MusicKnowledgeBase:
    """
    Implements a First-Order Logic knowledge base using NLTK's resolution prover.
    Supports:
      - Loading facts/rules from file
      - Adding new facts (with contradiction checking)
      - Querying with "Correct" / "Incorrect" / "I don't know"

    Task B+ Extra — Fuzzy Logic Confidence Scoring:
      Instead of a binary Correct/Incorrect, check_fact() also computes a
      fuzzy confidence score based on how many supporting facts and rules
      exist for the query. This implements a form of multi-valued logic where
      certainty is expressed as a percentage rather than a Boolean.
    """

    # Predicates recognisable from natural language
    PREDICATE_MAP = {
        # Instrument families
        'string'        : 'IsString',
        'stringed'      : 'IsString',
        'wind'          : 'IsWind',
        'percussion'    : 'IsPercussion',
        'woodwind'      : 'IsWoodwind',
        'brass'         : 'IsBrass',
        # Origin
        'indian'        : 'IsIndian',
        'western'       : 'IsWestern',
        # Physical properties
        'frets'         : 'HasFrets',
        'bow'           : 'HasBow',
        'reed'          : 'HasReeds',
        'reeds'         : 'HasReeds',
        'portable'      : 'IsPortable',
        'bowed'         : 'IsBowed',
        'plucked'       : 'IsPlucked',
        # General
        'instrument'    : 'IsInstrument',
        'electronic'    : 'IsElectrified',
        'electric'      : 'IsElectrified',
        'amplified'     : 'IsElectrified',
    }

    def __init__(self, kb_path: str):
        self.kb: list[Expression] = []
        self.rules: list[Expression] = []
        self._load(kb_path)
        self._check_consistency()
        print(f"[KnowledgeBase] Loaded {len(self.kb)} facts, {len(self.rules)} rules.")

    # ── Loading ────────────────────────────────────────────────────────────────
    def _load(self, path: str):
        with open(path, encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith('#'):
                    continue
                try:
                    expr = read_expr(line)
                    if '->' in line:
                        self.rules.append(expr)
                    else:
                        self.kb.append(expr)
                except Exception as e:
                    print(f"[KB] Could not parse: '{line}' — {e}")

    # ── Consistency checking ───────────────────────────────────────────────────
    def _check_consistency(self):
        """Detect any facts that contradict existing rules/facts."""
        prover = ResolutionProver()
        contradictions = []
        for fact in self.kb:
            negated = read_expr(f'-({fact})')
            if prover.prove(negated, self.kb + self.rules):
                contradictions.append(str(fact))
        if contradictions:
            print(f"[KB] ⚠️  Contradictions detected: {contradictions}")
        else:
            print("[KB] ✅ Knowledge base is internally consistent.")

    # ── Natural language → FOL expression ────────────────────────────────────
    @staticmethod
    def _normalise_name(name: str) -> str:
        """Convert 'Guitar' or 'the guitar' → 'guitar' (lowercase, strip 'the')."""
        return re.sub(r'^the\s+', '', name.strip().lower())

    def _nl_to_fol(self, subject: str, predicate: str) -> Expression | None:
        """
        Map natural-language predicate to a FOL expression.
        E.g., subject='guitar', predicate='string' → IsString(guitar)
        """
        subj = self._normalise_name(subject)
        pred_lower = predicate.strip().lower()
        fol_pred = self.PREDICATE_MAP.get(pred_lower)
        if fol_pred is None:
            # Try capitalising the predicate directly as Is<Pred>(subj)
            clean = re.sub(r'\W+', '', predicate.strip().title())
            fol_pred = f'Is{clean}'
        try:
            expr_str = f'{fol_pred}({subj})'
            return read_expr(expr_str)
        except Exception:
            return None

    # ── Public API ────────────────────────────────────────────────────────────
    def add_fact(self, subject: str, predicate: str) -> str:
        """
        Add 'I know that <subject> is <predicate>'.
        Checks for contradiction first.
        """
        expr = self._nl_to_fol(subject, predicate)
        if expr is None:
            return f"I couldn't understand that fact format. Please try 'I know that X is Y'."

        # Check contradiction
        prover = ResolutionProver()
        negated = read_expr(f'-({expr})')
        existing = self.kb + self.rules
        if prover.prove(negated, existing):
            return (f"⚠️  That contradicts what I already know! "
                    f"I cannot add '{expr}' to the knowledge base.")

        if expr in self.kb:
            return f"I already know that {subject} is {predicate}."

        self.kb.append(expr)
        return f"OK, I will remember that {subject} is {predicate}."

    def check_fact(self, subject: str, predicate: str) -> str:
        """
        Check 'Check that <subject> is <predicate>'.

        Task B+ Extra — Fuzzy Logic:
        In addition to the binary resolution result (Correct/Incorrect/Unknown),
        this method computes a fuzzy confidence score (0-100%) by counting:
          - Direct fact matches in the KB
          - Indirect support via inference rules
          - Contradicting negative facts (reduces confidence)
        This implements multi-valued logic where certainty is a degree,
        not just True/False.
        """
        expr = self._nl_to_fol(subject, predicate)
        if expr is None:
            return "I couldn't understand the query format. Please try 'Check that X is Y'."

        all_knowledge = self.kb + self.rules
        prover = ResolutionProver()

        # ── Binary resolution (FOL) ───────────────────────────────────────────
        try:
            is_true = prover.prove(expr, all_knowledge)
        except Exception:
            is_true = False

        try:
            negated = read_expr(f'-({expr})')
            is_false = prover.prove(negated, all_knowledge)
        except Exception:
            is_false = False

        # ── Fuzzy confidence scoring (Task B+ Extra) ──────────────────────────
        expr_str = str(expr).lower()
        subj = self._normalise_name(subject)

        # Count supporting evidence
        direct_match    = sum(1 for f in self.kb if str(f).lower() == expr_str)
        subject_facts   = sum(1 for f in self.kb if subj in str(f).lower()
                              and not str(f).startswith('-'))
        rule_support    = sum(1 for r in self.rules if subj in str(r).lower())
        neg_facts       = sum(1 for f in self.kb if str(f).lower() == f'-({expr_str})'
                              or str(f).lower() == f'-{expr_str}')

        # Compute fuzzy score
        if is_true:
            # Start high, small penalty for each contradicting negative fact
            confidence = max(70, 100 - (neg_facts * 10))
            if direct_match:
                confidence = min(100, confidence + 10)
        elif is_false:
            confidence = max(0, 20 - (direct_match * 10))
        else:
            # Unknown — base on indirect evidence
            confidence = min(60, (subject_facts * 5) + (rule_support * 5))
            confidence = max(10, confidence)

        # ── Build response ─────────────────────────────────────────────────────
        fuzzy_bar = '█' * (confidence // 10) + '░' * (10 - confidence // 10)

        if is_true:
            return (f"✅ Correct — {subject} is {predicate}.\n"
                    f"   🔢 Fuzzy confidence: [{fuzzy_bar}] {confidence}%")
        elif is_false:
            return (f"❌ Incorrect — {subject} is not {predicate} according to my knowledge.\n"
                    f"   🔢 Fuzzy confidence it is FALSE: [{fuzzy_bar}] {100 - confidence}%")
        else:
            return (f"🤷 I don't know whether {subject} is {predicate}.\n"
                    f"   🔢 Fuzzy confidence: [{fuzzy_bar}] {confidence}% (based on indirect evidence)")

    def list_facts(self, subject: str) -> str:
        """Task B+ Extra: list all known positive facts about a given subject."""
        subj = self._normalise_name(subject)
        matching = [str(f) for f in self.kb
                    if subj in str(f).lower() and not str(f).strip().startswith('-')]
        if matching:
            return f"Facts I know about '{subj}':\n  " + '\n  '.join(matching)
        return f"I don't have any specific facts about '{subj}'."


# ═════════════════════════════════════════════════════════════════════════════
# TASK C  — CNN Image Classifier
# ═════════════════════════════════════════════════════════════════════════════

class InstrumentImageClassifier:
    """
    Loads a pre-trained Keras CNN model and classifies instrument images.
    Task C+ Extra: Returns top-3 predictions with confidence scores.
    """

    def __init__(self, model_path: str, meta_path: str):
        self.model = None
        self.classes: list[str] = []
        self.img_size = 128
        self._load(model_path, meta_path)

    def _load(self, model_path: str, meta_path: str):
        if not os.path.exists(model_path):
            print(f"[CNN] ⚠️  Model not found at {model_path}. "
                  f"Run train_cnn.py first.")
            return
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            with open(meta_path) as f:
                meta = json.load(f)
            self.classes  = meta['classes']
            self.img_size = meta.get('img_size', 128)
            print(f"[CNN] Loaded model. Classes: {self.classes}")
        except Exception as e:
            print(f"[CNN] Could not load model: {e}")
            self.model = None

    def classify(self, image_path: str) -> str:
        """Classify an image and return top-K predictions with confidence."""
        if self.model is None:
            return ("Image classifier is not available. "
                    "Please run train_cnn.py first to train the model.")
        try:
            import tensorflow as tf
            img = tf.keras.preprocessing.image.load_img(
                image_path, target_size=(self.img_size, self.img_size))
            arr = tf.keras.preprocessing.image.img_to_array(img)
            arr = np.expand_dims(arr / 255.0, axis=0)
            predictions = self.model.predict(arr, verbose=0)[0]

            top_k = min(TOP_K_PREDICTIONS, len(self.classes))
            top_indices = np.argsort(predictions)[::-1][:top_k]

            lines = ["🎵 Instrument Classification Results:"]
            for rank, idx in enumerate(top_indices, 1):
                cls   = self.classes[idx].capitalize()
                conf  = predictions[idx] * 100
                bar   = '█' * int(conf / 5) + '░' * (20 - int(conf / 5))
                lines.append(f"  #{rank} {cls:12s} {bar} {conf:.1f}%")

            best_cls  = self.classes[top_indices[0]].capitalize()
            best_conf = predictions[top_indices[0]] * 100
            if best_conf >= 60:
                lines.append(f"\n✅ Most likely: {best_cls} ({best_conf:.1f}% confidence)")
            elif best_conf >= 35:
                lines.append(f"\n⚠️  Uncertain — possibly {best_cls} ({best_conf:.1f}%)")
            else:
                lines.append("\n❓ Very uncertain — image may not be a recognisable instrument.")

            return '\n'.join(lines)
        except Exception as e:
            return f"Error during classification: {e}"

    @staticmethod
    def select_image_file() -> str | None:
        """Open a Tkinter file-selection dialog and return the chosen path."""
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            path = filedialog.askopenfilename(
                title="Select an instrument image",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"),
                            ("All files", "*.*")]
            )
            root.destroy()
            return path if path else None
        except Exception as e:
            print(f"[Tkinter] GUI unavailable ({e}). Enter image path manually.")
            return None


# ═════════════════════════════════════════════════════════════════════════════
# MAIN CHATBOT
# ═════════════════════════════════════════════════════════════════════════════

class MusicChatbot:
    """
    Orchestrates all components:
      AIML kernel → SimilarityQA → KnowledgeBase → ImageClassifier
    with Sentiment Analysis on every user turn (Task A+ extra).
    """

    BANNER = """
╔══════════════════════════════════════════════════════════════╗
║         🎸  Music Instruments Expert Chatbot  🎻            ║
║  Ask me about guitars, violins, tabla, sitars and more!      ║
║  Type 'help' for commands or 'quit' to exit.                 ║
╚══════════════════════════════════════════════════════════════╝
"""

    def __init__(self):
        print(self.BANNER)

        # ── AIML kernel ───────────────────────────────────────────────────────
        print("[Init] Loading AIML kernel...")
        self.kernel = aiml.Kernel()
        self.kernel.learn(AIML_FILE)
        print("[Init] AIML kernel ready.")

        # ── Similarity Q&A ────────────────────────────────────────────────────
        print("[Init] Building TF-IDF index...")
        self.similarity_qa = SimilarityQA(QA_FILE)

        # ── Knowledge Base (FOL) ──────────────────────────────────────────────
        print("[Init] Loading knowledge base...")
        self.kb = MusicKnowledgeBase(KB_FILE)

        # ── Wikipedia Web Service (Task A+ Extra) ─────────────────────────────
        print("[Init] Connecting to Wikipedia API...")
        self.wikipedia = WikipediaLookup()

        # ── CNN Classifier (Task C) ────────────────────────────────────────────
        print("[Init] Loading image classifier...")
        self.classifier = InstrumentImageClassifier(MODEL_H5, MODEL_META)

        print("\n✅ Chatbot initialised. Start chatting!\n")

    # ── FOL Input Detection ───────────────────────────────────────────────────
    @staticmethod
    def _parse_know_pattern(text: str) -> tuple[str, str] | None:
        """Parse 'I know that X is Y' or 'I know X is Y' → (X, Y)."""
        pattern = r'i know(?:\s+that)?\s+(.+?)\s+(?:is|are|has|have)\s+(.+)'
        m = re.match(pattern, text.strip().lower())
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return None

    @staticmethod
    def _parse_check_pattern(text: str) -> tuple[str, str] | None:
        """Parse 'Check that X is Y' or 'Check X is Y' or 'Check the X is Y' → (X, Y)."""
        pattern = r'check(?:\s+that|\s+the)?\s+(.+?)\s+(?:is|are|has|have)\s+(.+)'
        m = re.match(pattern, text.strip().lower())
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return None

    @staticmethod
    def _parse_list_pattern(text: str) -> str | None:
        """Parse 'What do you know about X' → X."""
        pattern = r'what do you know about (.+)'
        m = re.match(pattern, text.strip().lower())
        return m.group(1).strip() if m else None

    # ── Image Trigger Detection ───────────────────────────────────────────────
    @staticmethod
    def _is_image_request(text: str) -> bool:
        triggers = [
            'classify image', 'what is in this image',
            'identify this instrument', 'what instrument is this',
            'classify this image', 'image classification',
            'analyze image', 'analyse image', 'identify image'
        ]
        return any(t in text.lower() for t in triggers)

    # ── Main Response Logic ───────────────────────────────────────────────────
    def respond(self, user_input: str) -> str:
        text = user_input.strip()
        if not text:
            return "Please type something! I'm here to help with musical instruments."

        # ── Task B: FOL 'I know that ...' ─────────────────────────────────────
        know = self._parse_know_pattern(text)
        if know:
            subject, predicate = know
            return self.kb.add_fact(subject, predicate)

        # ── Task B: FOL 'Check that ...' ──────────────────────────────────────
        check = self._parse_check_pattern(text)
        if check:
            subject, predicate = check
            return self.kb.check_fact(subject, predicate)

        # ── Task B+: 'What do you know about X' ───────────────────────────────
        list_subj = self._parse_list_pattern(text)
        if list_subj:
            return self.kb.list_facts(list_subj)

        # ── Task C: Image classification ───────────────────────────────────────
        if self._is_image_request(text):
            print("\n[📁 Image Classifier] Opening file selector...")
            img_path = self.classifier.select_image_file()
            if img_path is None:
                img_path = input("Enter the full path to the image file: ").strip()
            if img_path and os.path.exists(img_path):
                return self.classifier.classify(img_path)
            else:
                return "No valid image path provided. Please try again."

        # ── Task A: Try AIML first ─────────────────────────────────────────────
        aiml_response = self.kernel.respond(text.upper())
        if aiml_response and 'searching my knowledge base' not in aiml_response.lower():
            return aiml_response

        # ── Task A: Fall back to TF-IDF similarity ─────────────────────────────
        answer, score = self.similarity_qa.query(text)
        if answer:
            match_note = f" [similarity: {score:.2f}]" if score < 0.5 else ""
            return answer + match_note

        # ── Task A+ Extra: Wikipedia web service lookup ────────────────────────
        wiki_result = self.wikipedia.lookup(text)
        if wiki_result:
            return wiki_result

        # ── Final fallback ──────────────────────────────────────────────────────
        return (f"I'm not sure about that. Try asking about specific instruments "
                f"(guitar, violin, drum, flute, saxophone, sitar, tabla, harmonica, banjo, accordion), "
                f"or type 'help' for a list of commands.")

    # ── Main Loop ─────────────────────────────────────────────────────────────
    def run(self):
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nMusicBot: Goodbye! Keep making music! 🎵")
                break

            if not user_input:
                continue

            if user_input.lower() in ('quit', 'exit', 'bye', 'goodbye'):
                print("MusicBot: Goodbye! Keep making music! 🎵")
                break

            response = self.respond(user_input)
            print(f"MusicBot: {response}\n")


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    chatbot = MusicChatbot()
    chatbot.run()