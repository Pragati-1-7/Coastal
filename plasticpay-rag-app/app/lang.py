"""Language detection for English / Hindi / Marathi / Hinglish (romanised Hindi)."""
from __future__ import annotations

import re

LANG_NAMES = {"en": "English", "hi": "Hindi (Devanagari script)", "mr": "Marathi (Devanagari script)",
              "hinglish": "Hinglish (Hindi written in English/Roman letters)"}

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_MR = {"आहे", "आहेत", "आणि", "काय", "किती", "मला", "माझ्या", "माझा", "माझी", "नाही", "करू", "पाहिजे", "कसे", "कसा",
       "कुठे", "केव्हा", "मिळेल", "मिळतात", "विकायचा", "विकू", "शकतो", "शकते", "तुम्ही", "आम्ही", "हवे", "द्या", "कचरा", "आमच्या",
       "होते", "किलोला", "कोणता", "कोणती", "ची", "चा", "चे", "ला", "कधी", "असते", "असतो", "असतात", "कोठे",
       "किंवा", "मिळतो", "मिळते", "घेतो", "घेते", "करायचे", "सांगा", "माझ्याकडे", "आमच्याकडे", "विकत", "दर"}
_HI = {"है", "हैं", "और", "क्या", "कितना", "कितने", "मुझे", "मेरे", "मेरा", "नहीं", "चाहिए", "कैसे", "कहाँ", "कहां", "कब",
       "मिलेगा", "मिलते", "बेचना", "बेचूं", "सकता", "सकती", "आप", "हम", "दो", "का", "की", "के", "को", "में", "पर", "होगा"}
_HINGLISH = {"kya", "kitna", "kitne", "kaise", "kahan", "kab", "hai", "hain", "mujhe", "mera", "mere", "nahi", "chahiye",
             "paisa", "paise", "milega", "bechna", "becho", "kachra", "kachre", "kaun", "kaunsa", "aur", "bhi", "kabadi",
             "kilo", "rupaye", "karna", "karu", "batao", "bata", "ka", "ki", "ke", "ko", "mein"}


def detect_language(text: str, hint: str | None = None) -> str:
    """hint = language chosen in the UI; used when the text itself is ambiguous."""
    words = re.findall(r"[\wऀ-ॿ]+", text.lower())
    if _DEVANAGARI.search(text):
        mr = sum(w in _MR for w in words) + 2 * sum(w.endswith(("च्या", "ल्या", "ायचा", "ायचे")) for w in words)
        hi = sum(w in _HI for w in words)
        if mr > hi:
            return "mr"
        if hi > mr:
            return "hi"
        return hint if hint in ("hi", "mr") else "hi"
    hing = sum(w in _HINGLISH for w in words)
    if hing >= 2 or (hing >= 1 and len(words) <= 4):
        return "hinglish"
    if hint in ("hi", "mr") and len(words) <= 2:
        return hint
    return "en"


# UI strings used by guardrail messages (the LLM handles normal answers)
MESSAGES = {
    "injection": {
        "en": "I can only help with selling sorted waste, prices, collection and safety. Please ask about that.",
        "hi": "मैं सिर्फ़ छँटा हुआ कचरा बेचने, दाम, कलेक्शन और सुरक्षा के बारे में मदद कर सकता हूँ। कृपया इसी बारे में पूछें।",
        "mr": "मी फक्त वेगळा केलेला कचरा विकणे, दर, कलेक्शन आणि सुरक्षितता याबद्दल मदत करू शकतो. कृपया त्याबद्दल विचारा.",
        "hinglish": "Main sirf kachra bechne, daam, collection aur safety ke baare mein madad kar sakta hoon. Please usi ke baare mein poochiye.",
    },
    "too_long": {
        "en": "Your message is too long. Please ask a shorter question.",
        "hi": "आपका संदेश बहुत लंबा है। कृपया छोटा सवाल पूछें।",
        "mr": "तुमचा संदेश खूप मोठा आहे. कृपया छोटा प्रश्न विचारा.",
        "hinglish": "Aapka message bahut lamba hai. Chhota sawaal poochiye.",
    },
    "rate_limited": {
        "en": "Too many messages. Please wait a few minutes.",
        "hi": "बहुत सारे संदेश। कृपया कुछ मिनट रुकें।",
        "mr": "खूप संदेश आले. कृपया काही मिनिटे थांबा.",
        "hinglish": "Bahut saare messages. Kuch minute rukiye.",
    },
    "llm_down": {
        "en": "The assistant is busy right now. Here is what I found in the PlasticPay guide:",
        "hi": "सहायक अभी व्यस्त है। प्लास्टिकपे गाइड में यह जानकारी मिली:",
        "mr": "सहाय्यक सध्या व्यस्त आहे. प्लास्टिकपे मार्गदर्शकात ही माहिती मिळाली:",
        "hinglish": "Assistant abhi busy hai. PlasticPay guide mein yeh mila:",
    },
    "greeting": {
        "en": "Hello! I'm Kachra Saathi. I can tell you what PlasticPay pays for your sorted waste, who buys it, "
              "when collection is and how to stay safe. Try: \"How much for 5 kg PET bottles?\"",
        "hi": "नमस्ते! मैं कचरा साथी हूँ। मैं बता सकता हूँ कि छँटे हुए कचरे के कितने पैसे मिलेंगे, कौन खरीदता है, "
              "कलेक्शन कब है और सुरक्षित कैसे रहें। पूछिए: \"5 किलो बोतल के कितने पैसे?\"",
        "mr": "नमस्कार! मी कचरा साथी. वेगळ्या केलेल्या कचऱ्याचे किती पैसे मिळतील, कोण विकत घेतो, "
              "कलेक्शन कधी असते आणि सुरक्षित कसे राहावे हे मी सांगू शकतो. विचारा: \"5 किलो बाटल्यांचे किती पैसे?\"",
        "hinglish": "Namaste! Main Kachra Saathi hoon. Kachra bechne ke daam, kaun kharidta hai, collection kab hai "
                    "aur safety ke baare mein poochiye. Jaise: \"5 kg bottle ke kitne paise?\"",
    },
    "thanks": {
        "en": "You're welcome! Keep sorting, and keep the nallah clean.",
        "hi": "धन्यवाद! कचरा छाँटते रहिए और नाला साफ़ रखिए।",
        "mr": "धन्यवाद! कचरा वेगळा करत रहा आणि नाला स्वच्छ ठेवा.",
        "hinglish": "Shukriya! Kachra alag karte rahiye aur nallah saaf rakhiye.",
    },
    "unverified": {
        "en": "Note: please confirm exact rates in the Prices tab; the final amount is what the collector weighs.",
        "hi": "ध्यान दें: सही दाम 'दाम' टैब में देखें; अंतिम रकम तौल के अनुसार होगी।",
        "mr": "लक्षात घ्या: नेमके दर 'दर' टॅबमध्ये पहा; अंतिम रक्कम वजनानुसार ठरेल.",
        "hinglish": "Note: sahi daam Prices tab mein dekhiye; final amount tol ke hisaab se hoga.",
    },
}


_GREET = re.compile(r"^(hi+|hello+|hey+|yo+|hii+|helo|namaste|namaskar|ram ram|salaam|good (morning|afternoon|evening)|"
                    r"नमस्ते|नमस्कार|राम राम|हॅलो|हेलो)[\s!.,?]*(there|ji|bhai|dada|tai)?[\s!.,?]*$", re.I)
_THANKS = re.compile(r"^(thanks?|thank you|thx|ok(ay)? thanks?|dhanyavad|shukriya|धन्यवाद|शुक्रिया|आभार)[\s!.,?]*(ji)?[\s!.,?]*$", re.I)


def small_talk(text: str) -> str | None:
    """'greeting' / 'thanks' for messages that need no retrieval, else None."""
    t = (text or "").strip()
    if _GREET.match(t):
        return "greeting"
    if _THANKS.match(t):
        return "thanks"
    return None


def msg(key: str, lang: str) -> str:
    return MESSAGES[key].get(lang, MESSAGES[key]["en"])
