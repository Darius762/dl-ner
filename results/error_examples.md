# Error examples (test set)

## Invalid sequences of DistilBERT + softmax fixed by DistilBERT + CRF

```
words    Shannon is the U.S.  assistant secretary of state for Western Hemisphere affairs Earlier this month in    Caracas , Chavez supporters pelted the car of U.S.  Ambassador William Brownfield with eggs and vegetables as he left a charity event .
gold     B-per   O  O   B-geo O         O         O  O     O   B-org   I-org      I-org   O       O    O     O     B-geo   O B-per  O          O      O   O   O  B-org I-org      I-org   I-org      O    O    O   O          O  O  O    O O       O     O
softmax  B-per   O  O   B-geo O         O         O  O     O   B-org   I-org      O       O       O    O     O     B-geo   O B-per  O          O      O   O   O  B-org I-org      B-per   I-org      O    O    O   O          O  O  O    O O       O     O
crf      B-per   O  O   B-geo O         O         O  O     O   B-org   I-org      O       O       O    O     B-tim I-tim   O B-per  O          O      O   O   O  B-org I-org      I-org   I-org      O    O    O   O          O  O  O    O O       O     O
```

```
words    The Spanish football club Sevilla has won its first European football title by beating Middlesbrough of    England , 4-0   , in the UEFA  Cup   final in Eindhoven , the   Netherlands .
gold     O   B-gpe   O        O    B-org   O   O   O   O     O        O        O     O  O       B-org         O     B-geo   O O     O O  O   B-org I-org O     O  B-geo     O B-geo I-geo       O
softmax  O   B-gpe   O        O    B-geo   O   O   O   O     O        O        O     O  O       B-org         O     I-org   O B-geo O O  O   B-org I-org O     O  B-geo     O B-geo I-geo       O
crf      O   B-gpe   O        O    B-geo   O   O   O   O     O        O        O     O  O       B-org         I-org I-org   O O     O O  O   B-org I-org O     O  B-geo     O B-geo I-geo       O
```

```
words    The Hindi films My Name is Khan  and   Kiteswere recently filmed in Los   Angeles .
gold     O   O     O     O  O    O  B-per O     B-per     O        O      O  B-geo I-geo   O
softmax  O   B-gpe O     O  O    O  B-per I-org I-org     O        O      O  B-geo I-geo   O
crf      O   O     O     O  O    O  B-per O     B-art     O        O      O  B-geo I-geo   O
```

```
words    The announcement comes following a phone call from President Bush  to Abdul-Aziz al-Hakim , the leader of Iraq  's largest Shi'ite party .
gold     O   O            O     O         O O     O    O    O         B-per O  B-geo      I-geo    O O   O      O  B-geo O  O       O       O     O
softmax  O   O            O     O         O O     O    O    B-per     I-per O  B-geo      I-per    O O   O      O  B-geo O  O       O       O     O
crf      O   O            O     O         O O     O    O    B-per     I-per O  B-geo      I-geo    O O   O      O  B-geo O  O       O       O     O
```

```
words    Her 1,000-meter world record ( 0.051655093 ) set while winning gold in the 1,000-meter race at the 2002  Salt  Lake  City  Games still stands .
gold     O   O           O     O      O O           O O   O     O       O    O  O   O           O    O  O   B-tim O     B-geo I-geo O     O     O      O
softmax  O   O           O     O      O O           O O   O     O       O    O  O   O           O    O  O   B-tim B-eve I-geo I-geo O     O     O      O
crf      O   O           O     O      O O           O O   O     O       O    O  O   O           O    O  O   B-tim B-geo I-geo I-geo O     O     O      O
```

```
words    Leaders from around the world are in Warsaw to celebrate the 90th  anniversary of    Poland 's independence .
gold     O       O    O      O   O     O   O  B-geo  O  O         O   O     O           O     B-gpe  O  O            O
softmax  O       O    O      O   O     O   O  B-geo  O  O         O   B-tim O           I-tim B-gpe  O  O            O
crf      O       O    O      O   O     O   O  B-geo  O  O         O   B-tim I-tim       I-tim B-geo  O  O            O
```

```
words    The messages read : " Attack Sarkozy , Lyon  , April 5     ,     2007  . "
gold     O   O        O    O O O      B-per   O B-per O B-tim I-tim I-tim I-tim O O
softmax  O   O        O    O O B-org  I-per   O B-per O B-tim I-tim I-tim I-tim O O
crf      O   O        O    O O B-org  I-org   O B-per O B-tim I-tim I-tim I-tim O O
```

```
words    Since 1970  , its tasks have included verifying compliance with the nuclear Non-Proliferation Treaty .
gold     B-tim I-tim O O   O     O    O        O         O          O    O   O       O                 O      O
softmax  B-tim I-tim O O   O     O    O        O         O          O    O   O       O                 I-org  O
crf      B-tim I-tim O O   O     O    O        O         O          O    O   O       B-org             I-org  O
```

## Errors of the best DistilBERT model (DistilBERT + CRF)

```
words  Astronomers using the giant Keck  One   telescope atop a volcano in Hawaii have discovered a thermal hot spot on Saturn .
gold   O           O     O   O     B-org O     O         O    O O       O  B-geo  O    O          O O       O   O    O  O      O
pred   O           O     O   O     B-art I-art O         O    O O       O  B-geo  O    O          O O       O   O    O  B-geo  O
```

```
words  A gauge of future U.S.  economic activity shows the recession is likely to continue another three to    six   months before recovery begins .
gold   O O     O  O      B-geo O        O        O     O   O         O  O      O  O        O       O     O     O     O      O      O        O      O
pred   O O     O  O      B-geo O        O        O     O   O         O  O      O  O        O       B-tim I-tim I-tim O      O      O        O      O
```

```
words  Shannon is the U.S.  assistant secretary of state for Western Hemisphere affairs Earlier this month in    Caracas , Chavez supporters pelted the car of U.S.  Ambassador William Brownfield with eggs and vegetables as he left a charity event .
gold   B-per   O  O   B-geo O         O         O  O     O   B-org   I-org      I-org   O       O    O     O     B-geo   O B-per  O          O      O   O   O  B-org I-org      I-org   I-org      O    O    O   O          O  O  O    O O       O     O
pred   B-per   O  O   B-geo O         O         O  O     O   B-org   I-org      O       O       O    O     B-tim I-tim   O B-per  O          O      O   O   O  B-org I-org      I-org   I-org      O    O    O   O          O  O  O    O O       O     O
```

```
words  Will  plays a Date  Doctor attempting to help a client through the problems and challenges that come along with dating .
gold   B-per O     O B-art I-art  O          O  O    O O      O       O   O        O   O          O    O    O     O    O      O
pred   B-per O     O O     O      O          O  O    O O      O       O   O        O   O          O    O    O     O    O      O
```

```
words  Peruvian President Alan  Garcia Tuesday said he hoped the region could work together as a bloc to help Haiti .
gold   B-gpe    B-per     I-per I-per  B-tim   O    O  O     O   O      O     O    O        O  O O    O  O    B-tim O
pred   B-gpe    B-per     I-per I-per  B-tim   O    O  O     O   O      O     O    O        O  O O    O  O    B-geo O
```

```
words  Kadyrov is the son of the late Chechen president Akhmad Kadyrov , who was assassinated in 2004  .
gold   B-per   O  O   O   O  O   O    B-gpe   B-per     I-per  I-per   O O   O   O            O  B-tim O
pred   B-per   O  O   O   O  O   O    B-gpe   O         B-per  I-per   O O   O   O            O  B-tim O
```

```
words  The international police organization Interpol has issued a wanted notice for Abu   Musab al-Zarqawi , the leader of the al    Qaida in Iraq  terrorist network .
gold   O   O             O      O            B-geo    O   O      O O      O      O   B-per I-per I-per      O O   O      O  O   B-org I-org O  B-geo O         O       O
pred   O   O             O      O            B-geo    O   O      O O      O      O   B-org I-org B-per      O O   O      O  O   B-org I-org O  B-geo O         O       O
```

```
words  The AU    leaders are also expected to support a proposal calling for the continent to get two permanent seats and two non-permanent seats on an expanded U.N.  Security Council .
gold   O   O     O       O   O    O        O  O       O O        O       O   O   O         O  O   O   O         O     O   O   O             O     O  O  O        B-org I-org    I-org   O
pred   O   B-org O       O   O    O        O  O       O O        O       O   O   O         O  O   O   O         O     O   O   O             O     O  O  O        B-org I-org    I-org   O
```
