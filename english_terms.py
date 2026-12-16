"""Conservative script formatting for recognizable English loanwords in Bengali ASR."""

import re

# Prefer phrases and names confirmed in the user's reference call. Only replace
# words already present phonetically; never insert a missing word or name.
TERMS = (
    (r"গুড\s+আফ্টারনুন", "Good afternoon"),
    (r"ডেটা?\s+অ্যানালিটিক্স|ডেটা?\s+এনালিটিক্স", "Data Analytics"),
    (r"জেন\s+এ\s*আই", "Gen AI"),
    (r"এসডিএফ\s+বিল্ডিং", "SDF Building"),
    (r"ইন্দাস\s*নেট|ইন্দ্রাস\s*নেট|ইন্ডাস\s*নেট", "IndusNet"),
    (r"এনকোয়ারি|ইনকোয়ারি|এনকোয়াইরি", "enquiry"),
    (r"ইন্টারেস্টেড", "interested"),
    (r"প্রোডাকশন", "production"),
    (r"প্রজেক্ট|প্রোজেক্ট", "project"),
    (r"বিল্ডিং", "building"),
    (r"ফোর্থ\s+ফ্লোর", "4th floor"),
    (r"ফোর্থ\s+ফ্লোরে", "4th floor-এ"),
    (r"ফ্লোরে", "floor-এ"),
    (r"ফ্লোর", "floor"),
    (r"কোর্সটা", "courseটা"),
    (r"কোর্সের", "course-এর"),
    (r"কোর্স", "course"),
    (r"অফিস", "office"),
    (r"অফার", "offer"),
    (r"কস্টিং", "costing"),
    (r"ডিটেইলস", "details"),
    (r"ওয়ার্কিং", "working"),
    (r"টাইম", "time"),
    (r"নাম্বার|নম্বর", "number"),
    (r"ওকে", "Okay"),
    (r"হ্যালো", "Hello"),
)


def format_english_words(text):
    for phonetic, english in TERMS:
        text = re.sub(rf"(?<![\u0980-\u09ff])(?:{phonetic})(?![\u0980-\u09ff])",
                      english, text)
    return text
