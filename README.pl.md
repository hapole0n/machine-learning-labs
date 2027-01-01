[English](README.md) | **Polski**

![Nazwa projektu, 414 ręcznie pisanych cyfr, które przesuwają się po płaskiej mapie, gdy uczy się ich mała sieć, i rosnący do 87 procent udział dobrych odpowiedzi](docs/assets/banner.webp)

[![CI](https://github.com/hapole0n/machine-learning-labs/actions/workflows/ci.yml/badge.svg)](https://github.com/hapole0n/machine-learning-labs/actions/workflows/ci.yml)
[![Licencja: MIT](https://img.shields.io/badge/licencja-MIT-000080)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-008080)](pyproject.toml)

# Sześć laboratoriów uczenia maszynowego, zmierzonych jeszcze raz

Na laboratorium 6 z uczenia maszynowego pięciu najbliższych sąsiadów rozpoznało **45 z 45** kwiatów testowych i do odpowiedzi
trafiło 100%. Tutaj podział jest losowany 2000 razy. Średnia wynosi **96,3%**, a komplet 45 trafień zdarza się w 15% podziałów.

**Film na górze** to dodatek, na laboratoriach nie było sieci neuronowej. Sieć z tego pakietu uczy się dziesięciu cyfr. Jej
ostatnia warstwa ukryta ma tylko dwa neurony, dlatego każdy obrazek testowy ma swoje miejsce na płaskiej mapie. Kolor tła to
odpowiedź sieci, kolor cyfry to prawda. Żaden z 414 obrazków nie brał udziału w uczeniu. Na końcu dobrych jest 362, czyli 87%. Dla
20 różnych losowych startów wychodzi od 85 do 92%. Ten start został wybrany, bo jego mapę łatwo odczytać.

To repozytorium przechodzi tak samo przez laboratoria od 2 do 7. Algorytmy są napisane w numpy i sprawdzone testami względem
scikit-learn, scipy i statsmodels. Wyniki pochodzą z powtarzanej walidacji krzyżowej i mają przedziały, a każdą liczbę można
powtórzyć jednym poleceniem.

![Kolejne losowane podziały 150 kwiatów, histogram trafień rośnie i pokazuje, że 45 z 45 nie jest typowym wynikiem](docs/assets/lab6_splits.webp)

*Każdy podział bierze 45 kwiatów do testu (kolorowe), a uczy się na pozostałych 105. Czerwony słupek liczy podziały z takim wynikiem jak na laboratorium.*

## Co zostaje z każdego laboratorium

| Lab | Na laboratorium | Zmierzone ponownie |
|---|---|---|
| 2, skalowanie | parametry skalowania liczy się tylko na części treningowej | skalowanie podnosi wynik pięciu sąsiadów na winach z 69,6% do 96,1%. Jeśli skaler widział też test, pierwsze miejsce po przecinku się nie zmienia |
| 3, wielomiany | stopień wybrany według R2 na punktach treningowych | dla 13 kwiatów R2 zawsze wybiera najwyższy stopień, 8 z 8. Mediana jego błędu na innych kwiatach to 0,66 cm, a prostej 0,21 cm |
| 4, bez wyrazu wolnego | R2 = 0,954 | takie R2 porównuje model z zerem. Na danych o cukrzycy pokazuje 0,896, a względem średniej ten sam model ma 0,490 |
| 4, ridge czy lasso | lepsze jest lasso, potęgi do 49 nie były skalowane | na wymyślonej krzywej (200 losowań, mediany) błąd ridge spada po skalowaniu z 1513 do 5,1 punktu. Lasso ma 2,1, zwykły wielomian trzeciego stopnia 2,0 |
| 5, drzewo decyzyjne | 100% w treningu, 44 z 45 w teście | 93,6% w 100 podziałach (przedział 95%: od 89,9 do 97,3%). Wystarczą trzy poziomy: 94,7% |
| 6, K i C | wybrane na kwiatach testowych | wybrane wewnątrz części treningowej: 95,7% (od 91,8 do 99,7%) |
| 6, ARIMA | model (3,1,2) porównany na miesiącach użytych do dopasowania | na danych o CO2 przegrywa z prostą regułą "tak jak rok temu plus wzrost": 2,26 wobec 0,69 ppm. Model sezonowy ma 0,49 ppm |
| 7, k-means | jeden start dla każdego K | przy K = 8 laboratorium zatrzymało się na sumie kwadratów 51,2, najlepszy z 200 startów ma 46,3 |

Pliki kursu z ocenami, cenami domów i sprzedażą nie mają licencji, więc nie są publikowane. Laboratoria 3 i 4 oraz szereg czasowy
są powtórzone na innych danych i te wiersze porównują metodę, a nie te same liczby.

## Modele obok siebie

![Trafność z przedziałami dla sześciu modeli na irysach, winach, guzach piersi i cyfrach](docs/assets/models.png)

Każde ustawienie (głębokość, K, C) jest wybierane w podziałach wewnątrz części treningowej. Część, która daje wynik, nie bierze
udziału w wyborze. Linie to przedziały 95%, poszerzone według Nadeau i Bengio, bo podziały mają wspólne dane treningowe. Na
irysach i winach przedziały wszystkich uczonych modeli na siebie nachodzą. Na guzach przedział drzewa (od 91,0 do 96,3%) kończy
się tuż przed przedziałem sieci (od 96,4 do 98,8%), pozostałe pary na siebie nachodzą. Przy 150 do 569 przypadkach nie umiem
wskazać zwycięzcy.

### Nowe obrazki czy nowi ludzie

![Cyfry: podziały losowe i podziały na kolejne bloki](docs/assets/writers.png)

1797 cyfr napisało 13 osób. Losowy podział umieszcza tę samą osobę po obu stronach i test robi się łatwiejszy. Plik nie mówi, kto
napisał którą cyfrę, ale jego opis podaje 13 osób. Założenie jest takie, że obrazki stoją w kolejności zbierania. Za każdym razem
odkładany jest jeden z 13 kolejnych bloków, co w przybliżeniu odpowiada nowej osobie.

Coś traci każdy z pięciu modeli. Drzewo spada z 87,1 do 83,5%, sieć z 97,5 do 95,4%, regresja logistyczna z 96,7 do 94,8%. Najmniej
tracą najbliżsi sąsiedzi (z 98,8 do 98,1%) i SVM (z 99,1 do 98,8%). Przedziały obu rodzajów podziałów nachodzą na siebie w każdym
modelu, więc 13 osób to za mało, żeby powiedzieć, jak duża jest ta strata.

## Film z każdego laboratorium

**Lab 2, jednostki.** Prolinę liczy się w setkach, a alkohol w pojedynczych procentach, więc bez skalowania alkohol w ogóle się nie liczy.

![Pięć najbliższych butelek wina, gdy jednostki przechodzą od surowych do standaryzowanych](docs/assets/lab2_scaling.webp)

**Lab 3, stopień wielomianu.** Krzywa zbliża się do 13 niebieskich punktów i oddala od wszystkich innych.

![Wielomiany stopnia od 1 do 8 przez 13 kwiatów](docs/assets/lab3_degree.webp)

**Lab 4, lasso.** Rosnąca kara usuwa kolejne pomiary. Z siedmioma z dziesięciu błąd jest prawie taki sam.

![Wagi dziesięciu pomiarów, gdy rośnie kara](docs/assets/lab4_lasso.webp)

**Lab 5, drzewo.** Każde pytanie dzieli obszar na dwa. Ostatnie pytania padają z powodu pojedynczych kwiatów.

![Drzewo decyzyjne i jego obszary rosną pytanie po pytaniu](docs/assets/lab5_tree.webp)

**Lab 6, granice.** Mało sąsiadów po lewej i duże C po prawej działają tak samo: granica zagina się wokół pojedynczych kwiatów.

![Granice najbliższych sąsiadów i SVM](docs/assets/lab6_borders.webp)

**Lab 7, k-means.** Te same dane i te same kroki, inny start. Prawy dzieli gatunek setosa na dwie części i już tak zostaje.

![Kroki k-means z najlepszego i najgorszego z 60 startów](docs/assets/lab7_kmeans.webp)

## Dokładniej: skąd się bierze 100%

Test z 45 kwiatów ma grubą skalę: jeden kwiat to 2,2 punktu procentowego. Przedział 95% dla wyniku 45 z 45 sięga w dół do 92,1%
(Wilson), więc ten wynik od początku znaczył tylko "raczej powyżej 92%".

Potem dochodzi wybór. Na laboratorium kilka wariantów było sprawdzonych na tych samych 45 kwiatach i z nich wskazany został
najlepszy. Osiem jest powtórzonych tutaj: maszyny SVM z jądrem liniowym i RBF oraz trzy wartości K. W 24% z 2000 podziałów
przynajmniej jeden z ośmiu ma 45 z 45. Średnia najlepszego wynosi 97,2%, a żaden wariant osobno nie przekracza 96,3%. Różnica
bierze się z wybierania na teście.

Poprawka jest w [validation.py](src/mllabs/validation.py): `nested()` daje kandydatom tylko podziały części treningowej, a zewnętrzna
część testowa jest używana raz. Test w [test_measuring.py](tests/test_measuring.py) podaje jej losowe etykiety. Wybieranie na teście
pokazuje wtedy ponad 60% dla czystego przypadku, a `nested()` zostaje blisko 50%.

```mermaid
flowchart LR
  A[wszystkie kwiaty] --> B[zewnętrzna część treningowa]
  A --> C[zewnętrzna część testowa]
  B --> D[podziały wewnętrzne wybierają K albo C]
  D --> E[uczenie na całej części treningowej]
  E --> F[wynik, jeden raz]
  C --> F
```

![Prognozy modeli ARIMA na miesiącach, których nie widziały](docs/assets/forecast.png)

Szereg czasowy wymaga innego podziału. Prognoza jest sprawdzana 17 razy i tylko na miesiącach późniejszych niż te z dopasowania.
Na laboratorium błędy były porównywane na miesiącach z dopasowania, a tam sam pierwszy miesiąc, który nie ma poprzednika, daje dla
logarytmu CO2 błąd 0,25 zamiast 0,002.

## Co poszło nie tak i co zmieniłem

| Gdzie | Co było źle | Co się zmieniło |
|---|---|---|
| lab 6 | K i C wybrane na 45 kwiatach testowych | podziały zagnieżdżone, 2000 losowań, przedział |
| lab 3 | stopień 3 uznany za najlepszy według R2 na punktach treningowych | błąd na odłożonych kwiatach, 1000 losowań |
| lab 4 | model nie ma wyrazu wolnego, więc R2 i VIF porównują z zerem. VIF równy 18,5 usunął liczbę sypialni | obie wersje w `linear.py`. Dla danych o cukrzycy VIF wskaźnika masy ciała to 1,5 z wyrazem wolnym i 55 bez niego |
| lab 4 | dwa drogie domy usunięte, a zysk pokazany na części testowej | to nie jest powtórzone, kod tylko znajduje takie wiersze |
| lab 7 | krzywa łokcia z jednego startu dla każdego K | najlepszy z 200 startów. Przy K = 8 tylko 10% startów mieści się w 1% od najlepszego |
| lab 7 | trzy klastry uznane za właściwe, bo są trzy gatunki | wskaźnik silhouette, który nie zna gatunków, woli dwa: 0,55 wobec 0,46 |
| lab 7 | składowe policzone na danych standaryzowanych, wykres 3D na surowych | oba udziały są w `results.json`: 73,0% i 92,5% dla pierwszej składowej |
| to repozytorium | dla K = 1 pakiet trafia 44 z 45 kwiatów z laboratorium, scikit-learn 43 | jeden kwiat leży równie daleko od dwóch gatunków. Decyduje kolejność wierszy, obie odpowiedzi są poprawne |
| to repozytorium | pierwszy film o drzewie pokazywał podział z wynikiem 30 z 30 | teraz jest podział z wynikiem równym medianie, a obok średnia ze 100 podziałów |
| to repozytorium | przedziały dla cyfr liczyły 13 podziałów jako niezależne, choć mają wspólne dane treningowe | poszerzone jak wszystkie inne, 1,44 raza |

![Suma kwadratów k-means i silhouette dla najwyżej dziewięciu klastrów](docs/assets/restarts.png)

## Uruchomienie

```bash
git clone https://github.com/hapole0n/machine-learning-labs
cd machine-learning-labs
python3 -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
mllabs list
mllabs run lab3                                    # kilka sekund
mllabs run lab6                                    # 2000 podziałów, około dwóch minut
pytest
```

`mllabs run all --save results.json` powtarza każdą liczbę z tej strony. Najdłużej trwają cyfry, około piętnastu minut.
Filmy i wykresy: `pip install -e ".[pictures]"`, potem `python tools/films.py` i `python tools/charts.py`.

```python
from mllabs import data, validation
from mllabs.tree import Tree

d = data.iris()
print(validation.score_folds(Tree, d.X, d.y, validation.repeated_folds(d.y, 5, 20)).mean())
```

[notebooks/all_labs.ipynb](notebooks/all_labs.ipynb) przechodzi przez wszystkie laboratoria i ma zapisane wyniki. Filmy w pełnej
jakości są w [wydaniu](https://github.com/hapole0n/machine-learning-labs/releases/latest).

## Struktura

```text
src/mllabs   prepare, linear, logistic, tree, neighbours, svm, cluster, series, network: algorytmy
             metrics, validation: sposób mierzenia
             experiments, cli: każda liczba z tej strony
tests/       98 testów: względem scikit-learn, scipy i statsmodels, podziały, przedziały, liczby z tej strony
coursework/  odpowiedzi z laboratoriów od 2 do 7
tools/       filmy i wykresy
results.json wszystkie liczby i wersje bibliotek
```

## Dane

| Dane | Źródło | Warunki |
|---|---|---|
| iris | Fisher (1936), kopia w scikit-learn. Plik w UCI różni się w dwóch kwiatach | opis kopii nie podaje licencji |
| wine (Forina i inni), breast cancer Wisconsin (Wolberg, Street, Mangasarian), digits (Alpaydin, Kaynak) | UCI Machine Learning Repository, kopie w scikit-learn | o ile wiem, CC BY 4.0, aktualne warunki są na stronach UCI |
| diabetes | Efron, Hastie, Johnstone, Tibshirani (2004), kopia w scikit-learn | opis w scikit-learn nie podaje licencji, pliku nie ma w tym repozytorium |
| CO2 na Mauna Loa | Keeling i Whorf, kopia w statsmodels | domena publiczna według statsmodels |

## Ograniczenia

- Zbiory są małe i dobrze znane. Wyniki nic nie mówią o kwiatach, winach ani guzach spoza nich, a dane o guzach nie są badaniem
  medycznym.
- W zbiorze iris jeden kwiat występuje dwa razy. Został, tak jak na laboratoriach, więc może trafić na obie strony podziału.
- Bloki cyfr odpowiadają piszącym tylko w przybliżeniu. W jednym bloku mogą być cyfry dwóch osób.
- Algorytmy są napisane tak, żeby dało się je czytać. scikit-learn jest dużo szybszy, a SVM trzyma w pamięci całą macierz jądra.
- Modele ARIMA dopasowuje statsmodels. 4 z 17 dopasowań ARIMA(3,1,2) i 12 z 17 sezonowych zgłasza brak zbieżności, a pakiet ukrywa
  to ostrzeżenie. Przy 1000 kroków zamiast 100 te liczby i średnie (2,26 i 0,49 ppm) się nie zmieniają. Sam pakiet liczy
  autokorelację, prognozę odniesienia i test na późniejszych miesiącach.

## O projekcie

Laboratoria z przedmiotu Uczenie maszynowe, studia magisterskie, Politechnika Lubelska, jesień 2026. Sześć plików z laboratoriów
pochodzi z okresu od 12 listopada do 17 grudnia 2026.

Notatniki w `coursework/` to oczyszczone kopie z 26 grudnia 2026 i taką datę mają w gicie: są w nich tylko odpowiedzi i kod do
nich, bez treści ćwiczeń, kodu z szablonu i danych kursu. Jeden plik jest nietkniętym oryginałem ze swoją prawdziwą datą, to
rysunek drzewa z laboratorium 5 (3 grudnia). Do gita też trafił w grudniu 2026. Pakiet, testy i filmy mają datę dnia, w którym
powstały.

Kod: MIT, zobacz [LICENSE](LICENSE). Cyfry w pierwszym filmie pochodzą ze zbioru Alpaydina i Kaynaka, zobacz tabelę powyżej.
Czcionki w `tools/style/fonts`: SIL Open Font License.

Oleh Kropyva, mail@kropyva.com
