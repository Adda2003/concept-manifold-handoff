"""Concepts for the "where to steer" kill test (internal design notes, not in this repo).

Each concept: classes (label words read out at the readout token), the words that fill the template slot {x} per
class, templates (12; the first 8 are the train split), probes (the best one by clean accuracy is used), and an
optional few-shot prefix. Categorical concepts: the word is the class name itself (copy task). Attribute concepts:
several words per class, paired across classes (word j of class 0 <-> word j of class 1), so the counterfactual of a
prompt is the same template with the paired word.
"""
from src.data import DAYS, MONTHS

N_TRAIN_TEMPLATES = 8

_CAT = dict(
    days=dict(names=DAYS, probes=[". The day mentioned is", ". The day of the week in that sentence is"],
              templates=["Today is {x}", "The meeting is on {x}", "See you next {x}", "The store is closed every {x}",
                         "My favorite day of the week is {x}", "The package will arrive on {x}",
                         "We always go swimming on {x}", "The deadline was moved to {x}", "I was born on a {x}",
                         "The concert takes place this {x}", "Classes start again on {x}", "He called me last {x}"]),
    months=dict(names=MONTHS, probes=[". The month mentioned is", ". The month of the year in that sentence is"],
                templates=["This month is {x}", "The meeting is in {x}", "See you next {x}",
                           "The store is closed every {x}", "My favorite month of the year is {x}",
                           "The package will arrive in {x}", "We always go swimming in {x}",
                           "The deadline was moved to {x}", "I was born in {x}", "The concert takes place this {x}",
                           "Classes start again in {x}", "He called me last {x}"]),
    countries=dict(names=["France", "Germany", "Italy", "Spain", "Japan", "China", "India", "Russia", "Brazil",
                          "Canada", "Mexico", "Egypt", "Greece", "Turkey", "Poland", "Sweden", "Kenya", "Peru"],
                   probes=[". The country mentioned is", ". The country in that sentence is"],
                   templates=["Last summer we travelled to {x}", "My grandmother was born in {x}",
                              "The next match will be played in {x}", "She has always wanted to live in {x}",
                              "The company opened a new office in {x}", "He spent three years working in {x}",
                              "The parcel was sent from {x}", "Our flight was going to {x}",
                              "The famous painter grew up in {x}", "They bought a small house in {x}",
                              "The conference this year is held in {x}", "Most of the wine came from {x}"]),
    colours=dict(names=["red", "blue", "green", "yellow", "black", "white", "purple", "orange", "pink", "brown",
                        "grey"],
                 probes=[". The colour mentioned is", ". The color mentioned is"],
                 templates=["She painted the front door {x}", "His new car is {x}", "The walls of the room were {x}",
                            "My favourite colour has always been {x}", "The flag was mostly {x}",
                            "He wore a shirt that was {x}", "The flowers in the garden were {x}",
                            "They decided to make the logo {x}", "The old bicycle was painted {x}",
                            "Her dress for the party was {x}", "The sky that evening looked {x}",
                            "The cover of the book is {x}"]),
    numbers=dict(names=["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"],
                 probes=[". The number mentioned is", ". The number in that sentence is"],
                 templates=["The number she picked was {x}", "He counted slowly up to {x}",
                            "The final score of the game was {x}", "The answer to the question is {x}",
                            "Her lucky number has always been {x}", "The child held up fingers to show {x}",
                            "The code on the door ended with {x}", "On the dice he rolled a {x}",
                            "The bus we needed was number {x}", "The teacher asked us to write down {x}",
                            "The room on the left is number {x}", "The total came to exactly {x}"]),
    animals=dict(names=["dog", "cat", "horse", "cow", "pig", "sheep", "lion", "tiger", "bear", "wolf", "fox",
                        "rabbit", "mouse", "duck", "goat", "deer", "monkey"],
                 probes=[". The animal mentioned is", ". The animal in that sentence is the"],
                 templates=["In the field we saw the {x}", "The children were afraid of the {x}",
                            "Everyone at the farm loved the {x}", "The photographer finally found the {x}",
                            "At the zoo she wanted to see the {x}", "The story was about the {x}",
                            "Late at night we heard the {x}", "The vet came to look at the {x}",
                            "My little brother drew a picture of the {x}", "Nobody could catch the {x}",
                            "The old farmer fed the {x}", "In the snow there were tracks of the {x}"]),
    professions=dict(names=["doctor", "teacher", "lawyer", "nurse", "farmer", "pilot", "chef", "engineer",
                            "artist", "writer", "soldier", "driver", "baker", "judge", "scientist", "singer"],
                     probes=[". The job mentioned is", ". The profession mentioned is"],
                     templates=["After lunch she went to see the {x}", "The story was told by the {x}",
                                "Everyone in town respected the {x}", "We had a long talk with the {x}",
                                "The letter was written by the {x}", "The prize was given to the {x}",
                                "My cousin wants to become a famous {x}", "They waited outside for the {x}",
                                "The reporter interviewed the {x}", "The party was organised by the {x}",
                                "The children waved at the {x}", "Nobody had ever met the {x}"]),
)

SENTIMENT_PAIRS = [("good", "bad"), ("great", "terrible"), ("wonderful", "awful"), ("excellent", "poor"),
                   ("amazing", "horrible"), ("fantastic", "dreadful"), ("perfect", "disappointing"),
                   ("delightful", "disgusting"), ("superb", "mediocre"), ("brilliant", "boring"), ("nice", "nasty"),
                   ("lovely", "miserable"), ("beautiful", "ugly"), ("pleasant", "unpleasant")]
TENSE_PAIRS = [("walks", "walked"), ("works", "worked"), ("lives", "lived"), ("plays", "played"), ("sings", "sang"),
               ("runs", "ran"), ("eats", "ate"), ("writes", "wrote"), ("sleeps", "slept"), ("swims", "swam"),
               ("waits", "waited"), ("stays", "stayed"), ("cooks", "cooked"), ("dances", "danced"),
               ("studies", "studied"), ("talks", "talked"), ("sits", "sat"), ("stands", "stood"),
               ("teaches", "taught"), ("prays", "prayed")]
NUMBER_PAIRS = [("cat", "cats"), ("dog", "dogs"), ("car", "cars"), ("book", "books"), ("house", "houses"),
                ("tree", "trees"), ("bird", "birds"), ("girl", "girls"), ("boy", "boys"), ("apple", "apples"),
                ("chair", "chairs"), ("horse", "horses"), ("flower", "flowers"), ("window", "windows"),
                ("child", "children"), ("man", "men"), ("woman", "women"), ("door", "doors"), ("table", "tables"),
                ("box", "boxes")]

_ATTR = dict(
    sentiment=dict(labels=["positive", "negative"], pairs=SENTIMENT_PAIRS,
                   prefix="Review: The service was rude.\nSentiment: negative\n"
                          "Review: The view from the room was stunning.\nSentiment: positive\nReview: ",
                   probes=[".\nSentiment:"],
                   templates=["The food was {x}", "Honestly, the movie was {x}", "The hotel staff were {x}",
                              "Our trip to the coast was {x}", "The new album is {x}", "His latest book is {x}",
                              "The concert last night was {x}", "The customer service was {x}",
                              "The game we played was {x}", "Her performance was {x}", "The coffee here is {x}",
                              "The weekend overall was {x}"]),
    tense=dict(labels=["present", "past"], pairs=TENSE_PAIRS,
               prefix="Sentence: That is the town where my uncle jumps.\nTense: present\n"
                      "Sentence: This is the shop where the man laughed.\nTense: past\nSentence: ",
               # probes 2-3 added 2026-11-16 after Gemma-2B clean acc 0.544 with probe 1 (no tense steering result yet)
               probes=[".\nTense:", ".\nTense (present or past):", ". The verb in that sentence is in the"],
               templates=["This is the place where she {x}", "I know the house where he {x}",
                          "Nobody knows why the old man {x}", "That was the room where my father {x}",
                          "This is the park where the boy {x}", "I remember the street where my aunt {x}",
                          "Everyone wondered why the girl {x}", "That is the village where the teacher {x}",
                          "We found the hall where the woman {x}", "This is the garden where my sister {x}",
                          "I can still see the corner where the stranger {x}",
                          "That is the reason why the student {x}"]),
    plurality=dict(labels=["singular", "plural"], pairs=NUMBER_PAIRS,
                   prefix="Text: I fed the horse.\nNumber: singular\n"
                          "Text: She painted the walls.\nNumber: plural\nText: ",
                   # probes 2-3 added 2026-11-16 after Gemma-2B clean acc 0.658 with probe 1 (no steering result yet)
                   probes=[".\nNumber:", ".\nNumber (singular or plural):", ". The noun in that sentence is"],
                   templates=["In the garden I saw the {x}", "She quickly cleaned the {x}", "We talked about the {x}",
                              "He took a photo of the {x}", "Nobody noticed the {x}", "They finally found the {x}",
                              "I could hear the {x}", "The teacher pointed at the {x}", "My mother loves the {x}",
                              "Everyone watched the {x}", "The storm damaged the {x}", "Please do not touch the {x}"]),
)

CONCEPT_NAMES = list(_CAT) + list(_ATTR)  # the 10 kill-test concepts (unchanged)

# ---- confirmatory concepts (pre-registered in (internal design notes, not in this repo), 2026-11-16; never used before) -------------------
_CAT_NEW = dict(
    planets=dict(names=["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"],
                 probes=[". The planet mentioned is", ". The planet in that sentence is"],
                 templates=["Last night the telescope was pointed at {x}", "The probe is on its way to {x}",
                            "The students wrote a report about {x}", "Scientists have studied {x} for decades",
                            "The documentary was entirely about {x}", "My favourite object in the sky is {x}",
                            "The next mission will land on {x}", "The textbook has a whole chapter on {x}",
                            "They argued for an hour about {x}", "The old astronomer first described {x}",
                            "The poster in the classroom showed {x}", "She dreamed of travelling to {x}"]),
    elements=dict(names=["hydrogen", "oxygen", "carbon", "nitrogen", "helium", "iron", "gold", "silver", "copper",
                         "zinc", "lead", "sodium", "calcium", "sulfur", "neon", "lithium"],
                  probes=[". The element mentioned is", ". The chemical element in that sentence is"],
                  templates=["The sample was made of pure {x}", "The lab ordered a large quantity of {x}",
                             "The chemist carefully weighed the {x}", "The mixture contained a lot of {x}",
                             "The report was entirely about {x}", "The ring was made of {x}",
                             "The students tested the properties of {x}", "The tank was filled with {x}",
                             "The mine produced a great deal of {x}", "Her thesis focused on {x}",
                             "The test showed traces of {x}", "The factory depends on a steady supply of {x}"]),
    fruits=dict(names=["apple", "banana", "orange", "grape", "lemon", "cherry", "peach", "pear", "plum", "mango",
                       "melon", "lime", "coconut", "berry", "fig"],
                probes=[". The fruit mentioned is", ". The fruit in that sentence is the"],
                templates=["For breakfast she ate a {x}", "The basket on the table was full of {x}",
                           "He bought some fresh {x} at the market", "The cake was decorated with {x}",
                           "The children picked a ripe {x}", "My grandmother makes jam from {x}",
                           "The recipe calls for a single {x}", "Nobody wanted the last {x}",
                           "The tree behind the house grows {x}", "She squeezed the {x} into a glass",
                           "On the shelf there was a bowl of {x}", "He peeled the {x} slowly"]),
    vehicles=dict(names=["car", "bus", "train", "truck", "bike", "boat", "plane", "ship", "taxi", "van", "tram"],
                  probes=[". The vehicle mentioned is", ". The vehicle in that sentence is the"],
                  templates=["We were late because we missed the {x}", "He travelled to the city by {x}",
                             "The children waited for the {x}", "She was afraid of the {x}",
                             "The noise of the {x} woke everyone", "They finally managed to repair the {x}",
                             "The police stopped the {x}", "Everybody got on the {x}",
                             "The driver parked the {x}", "My father sold his old {x}",
                             "The story begins with a {x}", "A large {x} was blocking the road"]),
    instruments=dict(names=["piano", "guitar", "violin", "drum", "flute", "trumpet", "harp", "cello", "organ",
                            "banjo", "tuba", "clarinet"],
                     probes=[". The instrument mentioned is", ". The musical instrument in that sentence is the"],
                     templates=["She has played the {x} since childhood", "The concert opened with the {x}",
                                "He bought an expensive {x}", "The teacher showed us how to tune the {x}",
                                "Everyone enjoyed the sound of the {x}", "Their son wants to learn the {x}",
                                "The band is looking for someone who plays the {x}",
                                "The solo on the {x} was beautiful", "My uncle repairs the {x}",
                                "The room was filled with the music of the {x}", "She practised the {x} every day",
                                "A famous composer wrote a piece for the {x}"]),
    bodyparts=dict(names=["head", "hand", "arm", "leg", "foot", "eye", "ear", "nose", "mouth", "heart", "back",
                          "neck", "knee", "finger", "shoulder"],
                   probes=[". The body part mentioned is", ". The part of the body in that sentence is the"],
                   templates=["After the fall he could not move his {x}", "The doctor examined her {x}",
                              "She gently touched his {x}", "The pain in his {x} got worse",
                              "The nurse bandaged my {x}", "He hurt his {x} while playing football",
                              "The massage helped relax her {x}", "The tattoo was on his {x}",
                              "She felt a sharp pain in her {x}", "The coach told them to stretch the {x}",
                              "The patient complained about the {x}", "He covered his {x} with a scarf"]),
)

GENDER_PAIRS = [("king", "queen"), ("boy", "girl"), ("father", "mother"), ("brother", "sister"), ("son", "daughter"),
                ("uncle", "aunt"), ("husband", "wife"), ("prince", "princess"), ("nephew", "niece"),
                ("waiter", "waitress"), ("grandfather", "grandmother"), ("lord", "lady"), ("actor", "actress"),
                ("emperor", "empress"), ("hero", "heroine"), ("host", "hostess")]
TEMP_PAIRS = [("hot", "cold"), ("warm", "cool"), ("boiling", "freezing"), ("burning", "icy"),
              ("sweltering", "chilly"), ("steaming", "frosty"), ("tropical", "arctic"), ("toasty", "bitter"),
              ("blazing", "wintry"), ("scalding", "chilled"), ("sunny", "snowy"), ("heated", "frozen"),
              ("scorching", "frigid"), ("muggy", "crisp")]

_ATTR_NEW = dict(
    gender=dict(labels=["male", "female"], pairs=GENDER_PAIRS,
                prefix="Text: Dad called me this morning.\nGender: male\n"
                       "Text: Mom called me this morning.\nGender: female\nText: ",
                probes=[".\nGender:", ".\nGender (male or female):", ". The person in that sentence is"],
                templates=["In the story the {x}", "I talked to the {x}", "Everyone admired the {x}",
                           "Yesterday we met the {x}", "The newspaper interviewed the {x}",
                           "Nobody believed the {x}", "She wrote a letter to the {x}",
                           "The crowd cheered for the {x}", "My friend is dating the {x}",
                           "The teacher praised the {x}", "They were waiting for the {x}",
                           "We all remember the {x}"]),
    temperature=dict(labels=["hot", "cold"], pairs=TEMP_PAIRS,
                     prefix="Text: The tea was piping.\nTemperature: hot\n"
                            "Text: The night was nippy.\nTemperature: cold\nText: ",
                     probes=[".\nTemperature:", ".\nTemperature (hot or cold):", ". The weather or object is"],
                     templates=["The water in the lake was {x}", "Outside the air felt {x}",
                                "The soup on the table was {x}", "The whole week was {x}",
                                "The room felt {x}", "The morning was {x}", "The bath was {x}",
                                "Their holiday was {x}", "The wind that day was {x}", "The coffee was {x}",
                                "The summer there is always {x}", "The metal handle was {x}"]),
)

NEW_NAMES = list(_CAT_NEW) + list(_ATTR_NEW)
ALL_NAMES = CONCEPT_NAMES + NEW_NAMES


def get(name):
    """dict(kind, labels, words [class][j], templates, probes, prefix)."""
    if name in _CAT or name in _CAT_NEW:
        c = _CAT[name] if name in _CAT else _CAT_NEW[name]
        return dict(kind="categorical", labels=list(c["names"]), words=[[n] for n in c["names"]],
                    templates=c["templates"], probes=c["probes"], prefix="")
    c = _ATTR[name] if name in _ATTR else _ATTR_NEW[name]
    return dict(kind="attribute", labels=list(c["labels"]), words=[[p[0] for p in c["pairs"]],
                                                                   [p[1] for p in c["pairs"]]],
                templates=c["templates"], probes=c["probes"], prefix=c["prefix"])
