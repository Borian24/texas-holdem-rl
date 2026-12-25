# Texas Hold'em RL

Projekt środowiska turniejowego Texas Hold'em oraz agentów reinforcement learning opartych na DQN i PPO.

## Instalacja

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Struktura

```text
checkpoints/                lokalne checkpointy modeli i raporty ewaluacji
logs/                       lokalne logi TensorBoard i terminala
scripts/
  csv_generator_v3.py       eksport raportów JSON do CSV
src/
  config.py                 parametry środowiska, treningu i ewaluacji
  environment.py            środowisko PettingZoo/RLCard
  models.py                 sieci Actor i Critic
  observation/              kodowanie stanu i statystyki przeciwników
  training/
    base_trainer.py         wspólna logika treningu
    learner_environment.py  jednoagentowy widok stołu używany w treningu
    train_dqn.py            trening DQN
    train_ppo.py            trening PPO
  evaluation/
    evaluator.py            wspólna logika ewaluacji
    evaluator_dqn.py        ewaluacja DQN
    evaluator_ppo.py        ewaluacja PPO
tests/                      testy środowiska i modeli
```

## Przestrzeń obserwacji

Obserwacja zawiera 222 liczby typu `float32` w zakresie [0, 1].
Indeksy w tabeli liczymy od zera, a oba końce podanych zakresów są włączone.
Dokładne stałe znajdują się w [schema.py](src/observation/schema.py).

Miejsca graczy w każdym bloku są względne. Najpierw występuje obserwujący
agent, potem trzy kolejne miejsca przy stole. Miejsca wyeliminowanych graczy
pozostają w wektorze. Skala żetonów `S` to początkowa suma żetonów turnieju,
czyli `NUM_PLAYERS × STARTING_CHIPS` (np. 4 × 200 = 800).

| Indeksy | Liczba | Znaczenie i kodowanie |
| --- | ---: | --- |
| 0–51 | 52 | Własne karty. Flaga 1 dla każdej posiadanej karty, 0 dla pozostałych. |
| 52–103 | 52 | Karty wspólne. Flaga 1 dla każdej odkrytej karty, przed flopem same zera. |
| 104–107 | 4 | Pozostałe stacki graczy, każdy podzielony przez S. |
| 108–111 | 4 | Wkłady graczy na aktualnej ulicy, podzielone przez S. |
| 112–115 | 4 | Łączne wkłady graczy w aktualne rozdanie, podzielone przez S. |
| 116–119 | 4 | Flagi uczestnictwa w turnieju. 1 oznacza gracza, który jeszcze nie odpadł. |
| 120–123 | 4 | Flagi spasowania w aktualnym rozdaniu. |
| 124–127 | 4 | Flagi all-in w aktualnym rozdaniu. |
| 128–131 | 4 | Pozycja buttona względem agenta, jedna jedynka na właściwym miejscu. |
| 132–135 | 4 | Ulica w kolejności preflop, flop, turn, river, jedna jedynka. |
| 136 | 1 | Aktualna pula podzielona przez S. |
| 137 | 1 | Kwota do sprawdzenia (to-call), ograniczona pozostałym stackiem agenta, podzielona przez S. |
| 138–157 | 20 | Ostatnia akcja każdego gracza, cztery bloki po 5 wartości. |
| 158–185 | 28 | Podsumowania czterech ulic, po 7 wartości na ulicę. |
| 186–203 | 18 | Statystyki trzech przeciwników, po 6 wartości na przeciwnika. |
| 204 | 1 | Pot odds, czyli to-call / (pula + to-call). Przy darmowym sprawdzeniu 0. |
| 205–213 | 9 | Aktualna kategoria układu, jedna jedynka. |
| 214–217 | 4 | Flagi drawów do koloru i strita. |
| 218–221 | 4 | Flagi struktury kart wspólnych. |

W obu blokach kart obowiązuje kolejność kolorów `S, H, D, C`
(pik, kier, karo, trefl), a w każdym kolorze rangi `A23456789TJQK`.
Lokalny indeks karty to `13 × indeks_koloru + indeks_rangi`.

W bloku ostatnich akcji każdy gracz otrzymuje pięć flag w kolejności
fold, check/call, raise-half-pot, raise-pot, all-in. Brak wcześniejszej akcji
w rozdaniu daje pięć zer. Cały blok jest zerowany przy nowym rozdaniu.

Podsumowania ulic występują w kolejności preflop, flop, turn, river.
Każdy blok ma pięć flag ostatniego agresora w kolejności brak agresora,
agent, następny gracz, kolejny gracz, ostatni gracz. Dalsze dwie wartości
to liczba calli i liczba podbić na tej ulicy, kodowane jako `n / (n + 1)`.
Check nie zwiększa liczby calli. All-in zwiększający zakład liczy się jako
podbicie, a all-in sprawdzający zakład jako call. Podsumowania są resetowane
przy rozpoczęciu rozdania.

Statystyki przeciwników zajmują kolejno indeksy 186–191, 192–197 i 198–203.
W każdym bloku występują następujące wartości.

| Pozycja w bloku | Statystyka | Kodowanie |
| --- | --- | --- |
| 0 | VPIP | Udział rozdań z dobrowolnym wkładem preflop. |
| 1 | PFR | Udział rozdań z podbiciem preflop. |
| 2 | Agresja | Liczba agresywnych akcji / (agresywne akcje + calle). |
| 3 | Fold-to-raise | Liczba pasów wobec podbicia / liczba sytuacji facing raise zliczonych przez tracker. |
| 4 | Showdown win rate | Wygrane showdowny / rozegrane showdowny. |
| 5 | Liczba obserwowanych rozdań | `min(liczba_rozdań / 100, 1)`. |

Przy zerowym mianowniku statystyka ma wartość 0. Statystyki są aktualizowane
po rozdaniu i zerowane na początku turnieju.

Kategorie układu pod indeksami 205–213 to kolejno wysoka karta, para,
dwie pary, trójka, strit, kolor, full, kareta i poker. Przed flopem kodowana
jest para albo wysoka karta. Od flopa wybierany jest najlepszy układ
pięciokartowy spośród własnych i wspólnych kart.

Flagi 214–217 oznaczają kolejno flush draw, open-ended straight draw,
gutshot i backdoor flush draw. Są obliczane na flopie i turnie, a backdoor
flush draw tylko na flopie. Przed flopem i na riverze wszystkie wynoszą 0.

Flagi 218–221 oznaczają kolejno sparowany board, połączony board,
two-tone i monotone. Board jest połączony, jeśli przynajmniej trzy różne
rangi należą do jednego możliwego strita. Two-tone oznacza dokładnie dwa
kolory na stole, a monotone dokładnie jeden. Pusty board daje cztery zera.

Środowisko PettingZoo zwraca słownik `observation` (wektor 222 wartości)
i `action_mask` (5 flag legalności akcji w kolejności jak w bloku ostatnich
akcji). Maska jest osobnym polem poza wektorem. Dla wyeliminowanego gracza
oba pola są wyzerowane. Adapter treningowy używa nazw `obs` i `mask`.

## Rozliczanie pul

Pula główna i pule boczne są rozliczane osobno według pokrytych wkładów.
Żetony gracza, który spasował, zasilają pule, do których je wpłacił.
Niesprawdzona część zakładu wraca do wpłacającego. W statystykach showdownu
gracz otrzymuje jedną wygraną za rozdanie, w którym zdobył co najmniej jedną
pulę, także w remisie. Sam zwrot wpłaty nie daje wygranej.

Przy remisie każdą pulę dzielimy po równo. Pozostałe pojedyncze żetony
przyznajemy remisującym zwycięzcom w kolejności miejsc, zaczynając za buttonem.

## Minimalne podbicie

Dostępne są dwie wielkości podbić. Pula oznacza żetony na stole sprzed
wykonania akcji, a `to-call` to kwota potrzebna do wyrównania stawki.

- `Raise Half Pot`: `to-call + max(minimalne podbicie, floor(pula / 2))`.
- `Raise Pot`: `to-call + max(minimalne podbicie, pula)`.
- `All-in`: wszystkie pozostałe żetony gracza, jeśli ruch zwiększa stawkę.

Przy blindach 1/2, puli 3 i standardowym stacku 200 pierwszy gracz może
wyrównać za 2, podbić za 4 lub 5, wejść all-in za 200 albo spasować.
Maska wyłącza zwykłe podbicie, jeśli wpłata jest większa lub równa
pozostałemu stackowi. Jeśli obie kwoty podbić osiągają to samo minimum,
obie akcje są równoważne. Zasady obowiązują na wszystkich ulicach.

Wersja wielkości podbić (`ACTION_SIZING_VERSION`) jest zapisywana w stanie
treningu i w raportach. Pełne wznowienie i odtworzenie raportu wymagają
zgodnej wersji zasad, ponieważ wcześniejsze wyniki i doświadczenia mają
inną semantykę akcji. Wagi można nadal wczytać do nowej ewaluacji.

Minimum na początku każdej ulicy to jeden duży blind. Pełne podbicie
ustala nowe minimum równe wzrostowi stawki. Krótki all-in może zwiększyć
stawkę bez zmiany minimum. Gracz, który już działał, odzyskuje prawo
do podbicia, gdy stawka wzrośnie od jego ruchu co najmniej o pełne minimum.
W ten sposób kilka krótkich all-inów może wspólnie ponownie otworzyć
licytację dla danego gracza.

## Rotacja buttona

Po rozdaniu button przechodzi na kolejne aktywne miejsce zgodnie z ruchem wskazówek zegara.
Gdy przy stole po raz pierwszy zostają dwie osoby, poprzedni duży blind przejmuje button
i płaci mały blind, jeśli nadal gra. Jeśli odpadł, obowiązuje zwykła kolejność.
W kolejnych rozdaniach heads-up gracze zamieniają się rolami.

## Trening

Parametry środowiska, treningu i ewaluacji znajdują się w `src/config.py`.
Ustaw `TRAINING_PHASE = 1` dla treningu przeciw botom Random, Passive i Mixed.
Dla fazy 2 wybierz `TRAINING_PHASE = 2` i podaj model bazowy albo pełny
checkpoint do wznowienia.

Trenerzy liczą decyzje ucznia. Między jego ruchami nakładka rozgrywa akcje
pozostałych graczy. `--decisions` określa liczbę nowych decyzji treningowych
i musi być wielokrotnością długości epoki danego algorytmu.
Ustawienia domyślne są dostępne przez `--help`.

Ewaluacja okresowa wybiera najlepszy checkpoint według średniego NPS w
panelu walidacyjnym. Końcowa ewaluacja używa osobnego zakresu seedów.
Limity oraz liczba turniejów i skład paneli pochodzą z konfiguracji.

Każdy trening DQN otrzymuje nazwę i seed. Nazwa oddziela jego modele, raporty
ewaluacji oraz wykresy od pozostałych eksperymentów. Przykład pojedynczego
runu:

```bash
PYTHONPATH=src .venv/bin/python src/training/train_dqn.py \
  --run-name baseline_seed_11001 \
  --seed 11001
```

Nowy trening DQN zapisuje także `training_state_latest.pth` i
`training_state_final.pth`. Zawierają wagi, sieć docelową, optymalizator oraz
liczniki potrzebne do kontynuacji. Replay buffer nie jest zapisywany, dlatego
po wznowieniu kolektor ponownie zapełnia bufor. Domyślny budżet rozgrzewki
wynosi 10 000 decyzji.

Pełne checkpointy zapisują `decision_budget` z licznikami decyzji
treningowych, rozgrzewkowych i ich sumą dla danej fazy. Można je też odczytać
w TensorBoard w grupie `training/budget`. PPO ma zero decyzji rozgrzewkowych.
DQN, IQN i SAC zliczają rzeczywistą liczbę decyzji zebraną przez kolektor,
która przy równoległych stołach może przekroczyć zadane minimum. Suma
obejmuje każdą rozgrzewkę zapisaną w historii wznowień. Przy wczytaniu
starszego checkpointu bez historii rozgrzewki pole sumy ma wartość `null`,
a `recorded_warmup_decisions` pokazuje tylko znaną część kosztu.

Epsilon, checkpointy i walidacja nadal używają licznika decyzji treningowych.
Do porównania budżetów między algorytmami używaj sumy z rozgrzewką, bez
decyzji rywali i walidacji.

Kontynuacja o kolejne 250 000 decyzji z nowego stanu treningowego:

```bash
PYTHONPATH=src .venv/bin/python src/training/train_dqn.py \
  --run-name baseline_seed_11001 \
  --seed 11001 \
  --resume checkpoints/dqn/baseline_seed_11001/training_state_final.pth \
  --decisions 250000
```

Stany zapisane przez dawny wieloagentowy kolektor są celowo odrzucane, bo
zawierają model uczony na przejściach pomiędzy perspektywami różnych graczy.
Pierwszy trening po tej poprawce należy rozpocząć od zera. Stare checkpointy
można zachować wyłącznie jako materiał porównawczy w ewaluacji.

Trener blokuje równoczesny zapis dwóch przebiegów DQN do tego samego katalogu.

Checkpointy każdego DQN są zapisywane w osobnym katalogu:

```text
checkpoints/dqn/<run-name>/best.pth
checkpoints/dqn/<run-name>/latest.pth
checkpoints/dqn/<run-name>/final.pth
checkpoints/dqn/<run-name>/training_state_step_000100000.pth
checkpoints/dqn/<run-name>/training_state_step_000200000.pth
checkpoints/dqn/<run-name>/training_state_final.pth
checkpoints/ppo/<run-name>/best.pth
checkpoints/ppo/<run-name>/final.pth
```

Pliki `training_state_step_*` zachowują pełny stan DQN co 100 000 decyzji
(10 epok). Można ich użyć do wznowienia albo jako punktu startowego kolejnej
fazy. Pliki `step_*`, `best.pth`, `latest.pth` i `final.pth` zawierają wagi
przeznaczone do porównywania modeli. Replay buffer nie jest zapisywany.

## Długi trening DQN na macOS

Z katalogu repozytorium, po instalacji zależności, ustaw w `src/config.py`
`TRAINING_PHASE = 1` i uruchom poniższą komendę. `caffeinate -i` zapobiega
uśpieniu systemu z bezczynności, zachowując możliwość wygaszenia ekranu.

```bash
PYTHONPATH=src caffeinate -i .venv/bin/python src/training/train_dqn.py \
  --run-name overnight_phase1_seed_11001 \
  --seed 11001 \
  --decisions 10000000 \
  --evaluation-interval 250000
```

Podczas właściwej pętli treningowej naciśnij `Ctrl+C` raz, aby zapisać stan.
Aby kontynuować, powtórz komendę z tym samym seedem i nazwą oraz dodaj
`--resume checkpoints/dqn/overnight_phase1_seed_11001/training_state_latest.pth`.
Jeśli przebieg zakończył się normalnie, możesz wznowić z
`training_state_final.pth`. `--decisions` oznacza nowy budżet sesji.

Postęp, loss i epsilon można oglądać w TensorBoard.

```bash
.venv/bin/tensorboard --logdir logs/dqn
```

## Self-play DQN

Ustaw `TRAINING_PHASE = 2` w `src/config.py` i wskaż checkpoint DQN z fazy 1.
Może to być plik wag lub pełny `training_state_*.pth` zawierający wagi polityki.

```bash
PYTHONPATH=src .venv/bin/python src/training/train_dqn.py \
  --run-name phase2_selfplay_seed_11001 \
  --seed 11001 \
  --base-model checkpoints/dqn/baseline_seed_11001/best.pth
```

Uczeń, jego sieć docelowa i pierwsza kopia przeciwnika zaczynają z wag fazy 1.
Co `DQN_FULL_STATE_INTERVAL_DECISIONS` do puli trafia zamrożona kopia sieci
ucznia. Każdy rywal losuje model na początku turnieju i wybiera ruch o
najwyższej wartości Q spośród legalnych akcji. Harmonogram eksploracji ucznia
używa dotychczasowych ustawień DQN.

Pełny stan treningowy zapisuje pule przeciwników. Przy wznowieniu wskaż
`--resume checkpoints/dqn/phase2_selfplay_seed_11001/training_state_latest.pth`
i zachowaj leżący obok niego `baseline.pth`. Ponownie ustaw fazę 2.
Jeśli katalog zawiera tylko `training_state_final.pth`, użyj tego pliku.
Panel `baseline` jest częścią ewaluacji końcowej. Żeby uwzględnić go także
podczas walidacji okresowej, dodaj go do `VALIDATION_SUITES` przed startem.

## Model bazowy fazy 2 (DQN, PPO, IQN, SAC)

Przy pierwszym uruchomieniu fazy 2 wskaż model fazy 1 przez `--base-model`.
Trener zapisze zamrożoną politykę jako `baseline.pth` w katalogu przebiegu.
Pełne stany treningowe zawierają SHA-256 tej kopii. Ten sam przeciwnik
uczestniczy w końcowej ocenie ostatniego i najlepszego modelu.

Przy przenoszeniu eksperymentu zachowaj `baseline.pth` obok pliku
`training_state_*.pth` wskazanego przez `--resume`. Trener sprawdzi odcisk
przed zbieraniem doświadczeń i skopiuje bazę do nowego katalogu, jeśli
zmienisz `--run-name`. Gdy docelowy katalog zawiera inną bazę, wybierz nową
nazwę przebiegu. Nie zastępuj bazy aktualnymi wagami ucznia.

Pełne checkpointy fazy 2 zapisują skład i kolejność pul każdego środowiska
oraz odwołania do plików w `historical_weights/`. Identyczne wagi mają jeden
plik nazwany sumą SHA-256, wspólny dla środowisk i kolejnych zapisów tego
przebiegu. Wznowienie sprawdza sumę każdego wymaganego pliku. Starszy format
z wagami wewnątrz checkpointu jest nadal obsługiwany.

Do przeniesienia nowego pełnego checkpointu skopiuj razem
`training_state_*.pth`, `baseline.pth` i katalog `historical_weights/`.
Przy odczycie z projektu checkpointy w `archive/<data>/` mogą korzystać
z plików w katalogu przebiegu. Jeśli wyjmujesz archiwalny checkpoint,
umieść oba wymagane zasoby obok niego. Pliki wag mogą być potrzebne również
starszym checkpointom tego przebiegu.

Przy wznowieniu z samych wag lub zgodnego starszego stanu bez odcisku
podaj również `--base-model` ze źródłowymi wagami fazy 1. Bez zapisanego
odcisku nie da się potwierdzić, czy to oryginalny przeciwnik.
Pozostałe wymagania dotyczące wznowienia, w tym `--start-step` dla samych
wag, pozostają bez zmian.

### Sposób gry zamrożonych rywali

`HISTORICAL_INFERENCE_MODES` określa zachowanie rywali w fazie 2,
a `EVAL_INFERENCE_MODES` ustala domyślny tryb ewaluacji. DQN i IQN
domyślnie wybierają legalny ruch o najwyższej ocenie. PPO i SAC domyślnie
losują ruch z rozkładu polityki po uwzględnieniu maski. Tryb losowy IQN
korzysta z temperatury ustawionej w `HISTORICAL_SAMPLING_TEMPERATURES`.
IQN próbkuje kwantyle przy wyliczaniu ocen także w trybie greedy.

Checkpoint fazy 2 zawiera ustawienia wyboru akcji, identyfikatory
polityk w puli, przydziały rywali i stan ich generatora decyzji.
Wznowienie kontynuuje od kolejnego turnieju i używa zapisanych trybów.
Dla starszych plików bez tych ustawień obowiązują dotychczasowe tryby,
w tym losowanie IQN z temperaturą 0,01. Stan generatora z takiego pliku
nie jest dostępny. Rozpoczynane turnieje przy ustalonym seedzie dostają
powtarzalne ziarna.

## Protokół wznawiania w eksperymentach

Każda sesja ma pole `launch_mode` w `training_sessions/<session_id>.json`
oraz w pełnym checkpoincie. Metadane zawierają źródłowy plik, jego SHA-256,
krok źródłowy i sposób ustalenia tego kroku. Jeśli kroku nie da się ustalić,
jego wartość pozostaje pusta. Pole `session_warmup_decisions` podaje faktyczną
liczbę decyzji z nowej rozgrzewki, z zerem dla PPO. W trakcie niezakończonej
rozgrzewki pole ma wartość `null`.

| Tryb | Wejście | Co kontynuujemy |
| --- | --- | --- |
| `fresh` | Nowy trening fazy 1 | Nowe wagi, optymalizator i licznik od zera. |
| `phase_transfer` | Nowa faza 2 z `--base-model` | Wagi fazy 1 inicjalizują ucznia i bazowego rywala. Optymalizator, kolektor i liczniki zaczynają nową fazę. Stan dodatkowych sieci zależy od algorytmu i formatu źródła. |
| `full_resume` | `--resume training_state_*.pth` | Wagi i zapisany stan algorytmu, w tym optymalizator oraz sieci docelowe, jeśli występują. Odtwarzamy zapisany krok i numer następnego turnieju każdego workera, a w fazie 2 także skład puli, tryby gry rywali i bazę. |
| `weights_resume` | `--resume` z samymi wagami oraz `--start-step` | Wagi polityki i krok podany przez użytkownika. Optymalizator i kolektor są nowe. W fazie 2 pula budowana jest ponownie i trzeba wskazać bazę fazy 1. |

Pełne wznowienie zaczyna od nowych turniejów i nowych kolektorów.
DQN, IQN oraz SAC ponownie zapełniają bufor. Bieżące rozdania, zawartość
bufora i kompletny stan generatorów losowych ucznia oraz kolektorów nie są
odtwarzane. Dopuszczalne różnice względem przebiegu ciągłego to inne próbki
do aktualizacji, inna kolejność decyzji i w rezultacie inne wagi.
Historia obejmuje pracę utrwaloną w checkpointach. Nagłe przerwanie może
pozostawić dodatkowe decyzje wykonane po ostatnim zapisie poza tą historią.

W głównym porównaniu DDQN z PPO używamy przebiegów bez przerw w obrębie
danej fazy. Transfer między zaplanowanymi fazami jest częścią eksperymentu.
Pełne wznowienia raportujemy osobno z zachowanym kosztem dodatkowej
rozgrzewki. Start z samych wag jest osobnym wariantem. Jeśli badanie
zakłada wznowienia w głównej analizie, plan przerw, kryteria włączenia
przebiegów i budżet interakcji należy ustalić dla obu algorytmów przed
uruchomieniem eksperymentu. Przebiegi z nieznanym kosztem wcześniejszej
rozgrzewki nie służą do porównania pełnego kosztu.

Pełny checkpoint zawiera też najlepsze dotychczasowe wagi, wybrane przez
walidację, wraz z SHA-256 i krokiem ich zapisu. Przy wznowieniu w innym
katalogu te same wagi trafiają do oceny `final_best`, chyba że nowy model
poprawi rekord. Przy starszym checkpoincie trener próbuje odzyskać wagi
z katalogu źródłowego. Jeśli nie odnajdzie odpowiadających wag, zgłasza
ostrzeżenie i rozpoczyna ranking od nowa.

Test techniczny kolektora kończy epizod po maksymalnie 5000 decyzji ucznia
(`EVAL_SMOKE_MAX_LEARNER_DECISIONS`). Osiągnięcie limitu oznacza ucięcie
epizodu bez dopisywania miejsca turniejowego. Limit dotyczy kolektora
testowego trenerów. Walidacja i ocena końcowa mają własne limity.


## Ewaluacja

Identyfikator przebiegu jest wspólny dla sesji po pełnym wznowieniu.
Każdy start zapisuje plik `training_sessions/<session_id>.json` z wersją
kodu i zależności, stanem lokalnych zmian, seedami i faktycznymi
ustawieniami. Pełny checkpoint zawiera te same metadane. Zapis
`git_dirty: true` oznacza, że sam commit nie wystarcza do odtworzenia kodu.

Raport `*_summary.json` zawiera przepis ewaluacji oraz odwołania do kopii
ocenianych wag w katalogu `weights/`. SHA-256 przypina raport do konkretnych
plików nawet po zastąpieniu `best.pth`. `step` opisuje krok raportu,
a `provenance.model.created_step` krok powstania ocenianych wag, jeżeli jest
znany. Przenosząc raport do powtórzenia ewaluacji, skopiuj go razem
z katalogiem `weights/`. Polecenie weryfikuje sumy wag i korzysta z ustawień
zapisanych w raporcie.

```bash
PYTHONPATH=src .venv/bin/python -m evaluation.replay_report \
  "checkpoints/dqn/example/evaluations/final_best_step_000250000_greedy_<UUID>_summary.json" \
  --output-dir checkpoints/dqn/example/replay
```

W poleceniu użyj rzeczywistej nazwy raportu zamiast przykładu z `<UUID>`.
Powtórzenie używa aktualnie uruchomionego kodu i zainstalowanych zależności.
Wersję kodu i bibliotek zapisanych w raporcie można odczytać z `provenance.code`.


Każda zapisana ewaluacja tworzy też plik `*_tournaments.jsonl`.
Jeden wiersz odpowiada jednej próbie turniejowej, również zakończonej
na limicie akcji lub rozdań. Nieznane miejsce i NPS mają wartość `null`.
Zapisana zmiana żetonów dotyczy rozliczonych rozdań i może wynosić zero.

Schemat rotacji ustawia `EVAL_ROTATION_SCHEME` w `src/config.py`.

| Wartość | Losowanie talii przy 200 turniejach | Przedział dla średniej zmiany żetonów |
| --- | --- | --- |
| `independent` (domyślny) | 200 różnych seedów, po 50 turniejów na każdej pozycji | przybliżony przedział 95% oparty na niezależnych próbach |
| `shared_seed` | 50 grup po 4 rotacje, po jednym wspólnym seedzie w grupie | bootstrap całych grup, także przy niepełnej ostatniej grupie |

W obu schematach uczeń zmienia miejsce po każdej próbie, a panel i seed
pozwalają parować turnieje różnych modeli. Każdy wiersz JSONL zawiera
`rotation_group` (numer grupy lub `null` dla schematu independent).
Raport podaje połowę szerokości przybliżonego symetrycznego przedziału 95%.
Przy mniej niż dwóch niezależnych próbach lub grupach przedział pozostaje
pusty.

Nowy trening i samodzielna ewaluacja korzystają z konfiguracji.
Pełne wznowienie zachowuje schemat z checkpointu, aby wyniki dawnych i nowych
checkpointów były porównywalne. Odtworzenie raportu używa zapisanego
schematu. Zmianę schematu dla eksperymentu wprowadź przed rozpoczęciem
nowego przebiegu.

Do porównań sparowanych użyj panelu, seedu turnieju i miejsca ucznia.
Porównuj próby z tej samej wersji schematu ziaren i z tym samym składem
rywali. `tournament_index` oraz `learner_seat` są numerowane od zera.


```bash
PYTHONPATH=src python src/evaluation/evaluator_dqn.py
PYTHONPATH=src python src/evaluation/evaluator_ppo.py
```

## Testy

```bash
PYTHONPATH=src python -m unittest discover -s tests
```
