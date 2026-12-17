# Thoraxfoto’s augmenteren met CUDA

Dit programma maakt van elke thoraxfoto standaard 29 varianten. Het schrijft een horizontale spiegeling, rotaties van −5° en +5°, en belichtingsvarianten. Voor elk van vier bewegingen schrijft het een versie met bewegingsonscherpte en past het daarna dezelfde spiegeling en rotaties toe. Ook de versie met korrel krijgt dezelfde spiegeling en rotaties. De uitvoer behoudt de oorspronkelijke afmetingen en bestaat uit 16-bits grijswaarden-PNG’s.

## 1. Bouwen op Linux of WSL

Je hebt een NVIDIA-driver, de CUDA Toolkit met `nvcc`, een compatibele C++17-compiler en de ontwikkelbestanden van libpng 1.6 of nieuwer nodig. Python 3 is nodig voor het downloadscript. Op Ubuntu kun je de algemene bouwtools installeren met:

```bash
sudo apt install build-essential libpng-dev python3
```

### Rechtstreeks met nvcc

Voer de volgende opdrachten uit vanuit de map `cxr-augmentation`. Deze methode werkt zonder CMake als `nvcc` de optie `-std=c++17` ondersteunt.

```bash
nvidia-smi
nvcc --version
mkdir -p build
nvcc -O3 -std=c++17 -DCXR_ENABLE_CUDA=1 --fmad=false \
  -Xcompiler=-ffp-contract=off -o build/cxr_augment \
  src/main.cpp src/png_io.cpp src/transform.cpp src/cuda_backend.cu -lpng
```

Voor de lab-GPU met compute capability **3.5** voeg je `-arch=sm_35` toe aan het `nvcc`-commando. De toolkit moet die architectuur ondersteunen. [NVIDIA documenteert de ondersteuning in CUDA 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-compiler-driver-nvcc/index.html#gpu-feature-list).

#### Fout: `png.h: No such file or directory`

Op Ubuntu of Debian installeer je de ontwikkelbestanden met `sudo apt install libpng-dev`. Voer daarna hetzelfde bouwcommando opnieuw uit.

Zonder `sudo` kun je de pakketten downloaden en lokaal uitpakken. Voer dit vanuit `cxr-augmentation` uit:

```bash
mkdir -p build/debs
(
  cd build/debs || exit 1
  apt download libpng-dev zlib1g-dev || exit 1
  for package in ./*.deb; do
    dpkg-deb -x "$package" ../deps || exit 1
  done
)
```

Bouw daarna met de uitgepakte headers en bibliotheken:

```bash
libdir="build/deps/usr/lib/$(g++ -print-multiarch)"
nvcc -O3 -std=c++17 -DCXR_ENABLE_CUDA=1 --fmad=false \
  -Xcompiler=-ffp-contract=off -Ibuild/deps/usr/include/libpng16 \
  -o build/cxr_augment src/main.cpp src/png_io.cpp src/transform.cpp \
  src/cuda_backend.cu "$libdir/libpng16.a" "$libdir/libz.a" -lm
```

Voeg ook hier `-arch=sm_35` toe als je lab-GPU compute capability 3.5 heeft. De twee `.a`-bestanden vervangen `-lpng` in dit commando.

### Met CMake

Als CMake 3.18 of nieuwer beschikbaar is, kun je ook zo bouwen:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Voor compute capability **3.5** voeg je `-DCMAKE_CUDA_ARCHITECTURES=35` toe aan het eerste CMake-commando.

## 2. Dataset ophalen

De [Montgomery County CXR-set](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html) bevat 138 gedeïdentificeerde frontale thoraxfoto’s. De [PNG-bestanden staan rechtstreeks op de NLM-site](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/CXR_png/index.html) en vereisen geen account.

```bash
python3 download_montgomery.py --count 8
```

De beelden komen in `data/montgomery/`. Met `--count 0` haal je de volledige set op. Als de machine geen internettoegang heeft, kun je de PNG-map kopiëren vanaf een ander toestel. Voor een eigen dataset volstaat een map met PNG’s. Het programma leest alleen bestanden direct in die map.

## 3. Variaties genereren

```bash
./build/cxr_augment data/montgomery output
```

Voor `MCUCXR_0001_0.png` schrijft het programma deze negen bestanden naast de bewegingsvarianten en de beelden met korrel.

- `MCUCXR_0001_0_flip.png`
- `MCUCXR_0001_0_rot_-5.png`
- `MCUCXR_0001_0_rot_5.png`
- `MCUCXR_0001_0_overexposed.png`
- `MCUCXR_0001_0_underexposed.png`
- `MCUCXR_0001_0_rot_-5_overexposed.png`
- `MCUCXR_0001_0_rot_-5_underexposed.png`
- `MCUCXR_0001_0_rot_5_overexposed.png`
- `MCUCXR_0001_0_rot_5_underexposed.png`

Met `--angle -3 --angle 3` vervang je de standaardrotaties. De hoeken zijn gehele graden. Positieve hoeken draaien linksom. Met `--batch 1` beperk je het GPU-geheugenverbruik. Standaard verwerkt het programma maximaal vier opeenvolgende beelden met dezelfde afmetingen per batch. Met `--limit 2` verwerk je alleen de eerste twee beelden in alfabetische volgorde.

Met `--exposure 10` verlaag je de sterkte van beide belichtingsvarianten. De standaardwaarde is 20 en het bereik is 0 tot 50. Met `--exposure 0` schakel je de belichtingsvarianten uit. De standaardcurve verschuift middentonen maximaal 5% van het volledige grijswaardenbereik en bouwt de verschuiving af naar zwart en wit. Zo ontstaan er geen extra volledig zwarte of witte pixels door de belichtingsaanpassing.

### Korrel toevoegen

Met `--grain` kies je een geheel getal van 0 tot 100. De standaardwaarde 50 geeft een matige korrel. Met 0 sla je de korrelvarianten over. Met 100 verdubbel je de ruisamplitude ten opzichte van de standaardwaarde.

Voorbeeld in PowerShell na de CPU-build uit stap 4. Dit verwerkt één foto en schrijft de drie gewone geometrische varianten en vier varianten met korrel.

```powershell
.\build-cpu\cxr_augment.exe data/montgomery output-grain --cpu --limit 1 --grain 50 --motion-blur 0 --exposure 0
```

Op een computer met een NVIDIA-GPU kun je na de CUDA-build uit stap 1 de CPU- en GPU-uitvoer controleren en de beelden opslaan.

```bash
./build/cxr_augment data/montgomery output-grain-gpu --benchmark --limit 2 --runs 3 --grain 50 --motion-blur 0 --exposure 0
```

Controleer in de tabel de rij `grain` en de rijen met het voorvoegsel `grain_`. Voor gewone GPU-uitvoer laat je `--benchmark --runs 3` weg.

Het programma voegt één keer ruis toe aan het origineel (`_grain.png`). Het spiegelt dat beeld horizontaal (`_grain_flip.png`) en roteert hetzelfde beeld afzonderlijk naar elke ingestelde hoek (standaard `_grain_rot_-5.png` en `_grain_rot_5.png`). Bij rotatie kan de bilineaire interpolatie de korrel wat verzachten. De korrelvarianten staan los van de belichtingsvarianten en bewegingsonscherpte.

Het model gebruikt de PNG-grijswaarde als benadering voor het signaal. Bij wit is het verwachte aantal gesimuleerde fotonen 2048. Aan de afwijking van de Poissontelling voegt het programma onafhankelijke Gaussische uitleesruis toe (standaardafwijking 384 op 65535 bij sterkte 50). De sterkte schaalt beide bijdragen samen en geeft geen stralingsdosis aan. De beeldpositie in de alfabetisch gesorteerde invoer en de pixelpositie bepalen het ruispatroon. Bij dezelfde invoervolgorde blijft dit reproduceerbaar over batches en herhaalde uitvoeringen.

### Bewegingsonscherpte

| Achtervoegsel | Beweging |
| --- | --- |
| `_motion_arm` | Eén arm beweegt, met een lichte uitloop richting de borstkas. |
| `_motion_torso_turn` | Het bovenlichaam draait licht rond een punt lager in de romp. |
| `_motion_body_shake` | Het hele beeld beweegt met dezelfde vector, inclusief eventuele markeringen. |
| `_motion_gesture` | Een klein gebaar veroorzaakt lokale onscherpte bij de bovenarm. |

Per beweging schrijft het programma vier bestanden bij de standaardhoeken. Voor de armbeweging eindigen die op `_motion_arm.png`, `_motion_arm_flip.png`, `_motion_arm_rot_-5.png` en `_motion_arm_rot_5.png`. Elke beweging begint bij de originele afbeelding met de oorspronkelijke belichting. De richting en afstand worden automatisch bepaald. De bewegingszones zijn gebaseerd op de kadrering van een frontale thoraxfoto en lopen geleidelijk uit.

Het programma schat de plaats van de schouder en bovenarm op basis van vaste beeldverhoudingen. Bij afwijkende kadrering kunnen de zones naast de arm vallen. Voor kleine draaiingen volgt elke pixel de raaklijn aan de draaicirkel. Het programma neemt evenveel monsters aan beide zijden van de oorspronkelijke positie om een verschuiving te vermijden.

Met `--motion-blur 50` halveer je de bewegingsafstand. De standaardwaarde is 100, het bereik is 0 tot 200 en met `--motion-blur 0` sla je deze varianten over.

## 4. CPU en GPU vergelijken

### Tijd per bewerking meten

Gebruik de CUDA-versie uit stap 1 op een machine met een NVIDIA-GPU. Voer dit commando uit vanuit `cxr-augmentation`.

```bash
./build/cxr_augment --compare data/montgomery --limit 4 --batch 2 --runs 10
```

Dit meet de eerste vier beelden in batches van twee. Na één opwarmronde volgen tien metingen per variant en per batch. Het programma schrijft alleen een CSV-tabel naar de terminal. Met `> tijden.csv` achter het commando bewaar je de tabel.

| Rij | Afzonderlijk gemeten varianten op het origineel |
| --- | --- |
| `mirror` | Horizontaal spiegelen |
| `rotate` | Standaard −5° en +5°, instelbaar met `--angle` |
| `exposure` | Lichter en donkerder maken |
| `motion` | Armbeweging, rompdraaiing, schudden en klein gebaar |
| `grain` | Poissonruis en Gaussische uitleesruis toevoegen |

De tijden zijn gemiddelden in milliseconden **per beeld en per variant**. De rij `motion` geeft dus de gemiddelde tijd voor één beweging. De kolommen `variants` en `images` geven de aantallen. Met `--exposure 0`, `--grain 0` of `--motion-blur 0` laat je de bijbehorende rij weg.

Vergelijk `cpu_ms_per_image` met `kernel_ms_per_image` voor de rekentijd en met `gpu_with_copies_ms_per_image` voor de GPU-tijd inclusief beide geheugenkopieën. Een `speedup` van 2 betekent dat de GPU inclusief kopieën twee keer zo snel was als één CPU-thread. `max_pixel_difference` geeft het grootste verschil tussen beide resultaten. PNG-invoer en bufferallocatie vallen buiten de meting.

### Alle uitvoervarianten meten en opslaan

Gebruik `--benchmark` voor de tijden per uitvoerbestand, inclusief gecombineerde bewerkingen. Dit commando schrijft ook de PNG-beelden.

```bash
./build/cxr_augment data/montgomery output-benchmark --benchmark --limit 4 --batch 2 --runs 10
```

Het programma warmt de CPU- en GPU-versie per batch en transformatie eenmaal op. Daarna meet het beide versies meerdere keren en drukt het per transformatie de som van de batchgemiddelden af:

| Kolom | Wat wordt gemeten |
| --- | --- |
| `cpu_ms` | Transformatie op één CPU-thread |
| `kernel_ms` | Uitvoering van de kernel, gemeten met CUDA-events |
| `gpu_with_copies_ms` | Kopie naar de GPU, CUDA-aanroep en kopie terug naar de CPU |
| `speedup` | `cpu_ms / gpu_with_copies_ms`. Boven 1 is CUDA in deze meting sneller. |
| `max_pixel_difference` | Grootste absolute verschil tussen de CPU- en CUDA-uitvoer, op een schaal van 0 tot 65.535 |

PNG-invoer en uitvoer en bufferallocatie vallen buiten de meting. In de benchmark telt elke transformatie haar eigen upload mee. Bij gewone uitvoering hergebruiken de spiegeling en rotaties hetzelfde tussenresultaat per beweging of korrelbeeld. De benchmark controleert dat spiegelingen, korrelbeelden en belichtingsvarianten van het origineel pixel voor pixel gelijk zijn. Bij een rotatie of bewegingsonscherpte is het toegestane verschil één grijswaarde. Bij een rotatie met belichtingsaanpassing zijn dat twee grijswaarden.

Voor een vergelijking op de lab-pc kun je dezelfde beelden met `--batch 1`, `--batch 2` en `--batch 4` draaien. Noteer de GPU, de toolkitversie, het aantal beelden en de afmetingen bij je resultaten.

### Uitvoeren zonder GPU

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DCXR_ENABLE_CUDA=OFF
cmake --build build-cpu --parallel
./build-cpu/cxr_augment data/montgomery output-cpu --cpu
```

## Hoe de code werkt

- `src/main.cpp` leest de opties, groepeert beelden in batches en schrijft de uitvoer.
- `src/png_io.cpp` leest en schrijft PNG via libpng. Het behoudt 16-bits grijswaarden en zet 8-bits grijswaarden om met `waarde × 257`. RGB wordt omgezet naar grijswaarden.
- `src/cuda_backend.cu` bevat een kernel per transformatie. Elke thread schrijft één uitvoerpixel. De x- en y-dimensie van het grid volgen de beeldassen en de z-dimensie kiest het beeld binnen de batch.
- `src/transform.cpp` bevat de CPU-versie. De CPU en GPU delen de pixelberekeningen in `src/transform.hpp`. Bij rotatie bepaalt bilineaire interpolatie de waarde uit vier naburige pixels. Posities buiten het beeld worden zwart. Bij bewegingsonscherpte middelt het programma geïnterpoleerde monsters langs de beweging tijdens de gesimuleerde belichting.

Voor later gebruik bij phrase grounding moeten de coördinaten van bounding boxes of maskers dezelfde transformatie volgen. Controleer bij horizontale spiegeling ook beeldmarkeringen en tekst die links of rechts benoemt. Hou alle varianten van dezelfde patiënt bij elkaar bij het maken van een train-, validatie- of testsplit.
