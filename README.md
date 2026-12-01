# Algorithmique parallèle et répartie

Le cours
[Algorithmique parallèle et répartie](https://formations.univ-poitiers.fr/fr/index/master-XB/master-XB/master-informatique-JAJEEY0P/parcours-conception-logicielle-JAJEG53Q/algorithmique-parallele-et-repartie-KZRA9TIN.html)
(APR) du Master 1 informatique de l'université de Poitiers : threads, PRAM,
patrons parallèles, GPU et MPI, en Python.

## Contenu

| Dossier | Contenu |
|:--------|:--------|
| `cours/pdf/` | Les cinq chapitres du cours |
| `cours/exemples/` | Les programmes des chapitres |
| `cours/opp/` | Les patrons et les outils du cours, utilisés par ces programmes |
| `tp/` | Les sujets de TP, avec leur code, leurs tests et leurs benchmarks |

Chaque TP a son propre dossier `opp/`, qui contient seulement ce dont il a
besoin. Les fichiers présents à la fois dans le cours et dans un TP sont
identiques.

Les TP sont parfois corrigés en cours d'année.

Deux paquets indépendants sont utilisés :

- [unipram](https://pypi.org/project/unipram/) sert à tester des programmes PRAM
  (chapitres 2 et 3). Son simulateur vérifie qu'ils respectent le modèle. Sa
  [documentation](https://laveneau.github.io/unipram/) est en
  anglais, comme ses messages d'erreur ;
- [unigpu](https://pypi.org/project/unigpu/) sert à écrire des noyaux GPU en
  Python (chapitre 4). Son simulateur les exécute sans GPU.

## Installation

Il faut Python 3.12 ou plus récent.

```
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Le fichier `requirements.txt` indique ce qu'il faut ajouter pour votre GPU ou
pour MPI.

## Lancer les programmes du cours

Lancez-les depuis le dossier `cours/`, par exemple :

```
cd cours
python -m unipram exemples/cours2/maximum_crew.pram "[3, 9, 4, 1]" --model CREW
python -m exemples.cours4.premiers_noyaux --device sim --size 10000
mpiexec -n 4 python -m exemples.cours5.hello_mpi
```

## Faire les TP

Chaque dossier `tp/TPn` est indépendant : il contient le sujet (`TPn.pdf`) et
tout le code nécessaire. **Copiez-le dans votre dossier de travail**, hors de ce
dépôt : `git pull` pourra ainsi mettre les TP à jour sans toucher à votre code. Installez-y les paquets de son `requirements.txt`, puis
suivez le sujet.

```
python -m pytest            # votre programme est-il juste ?
python benchmark.py         # est-il efficace ?
```

Testez un seul TP à la fois : plusieurs TP ont des fichiers de même nom, et
pytest ne peut pas les tester ensemble.

## Utiliser un GPU NVIDIA avec Google Colab

Sans GPU NVIDIA, écrivez votre code sur votre machine, avec son GPU ou le
simulateur d'unigpu. Testez-le ensuite avec CUDA sur
[Google Colab](https://colab.research.google.com) :

- chaque TP sur GPU contient un notebook, `colab.ipynb`, et le sujet explique
  comment l'utiliser ;
- `cours/exemples/cours4/colab.ipynb` lance les exemples du chapitre 4.

## Vos solutions

**Ne publiez pas vos solutions.** Une copie (*fork*) d'un dépôt public est
publique elle aussi. Si vous utilisez git pour les TP, créez plutôt un dépôt
**privé**.

## Licences

- Le code, y compris celui des PDF, est sous [licence MIT](LICENSE.md).
- Le cours et les sujets de TP sont sous licence
  [CC BY-NC-SA 4.0](LICENSE-TEXTES.md).
- Les images des TP viennent d'autres sources. Leur origine et leur licence sont
  dans le fichier `LICENSE.md` de leur dossier : `images/` pour les
  [TP 5](tp/TP5/images/LICENSE.md), [TP 6](tp/TP6/images/LICENSE.md),
  [TP 7](tp/TP7/images/LICENSE.md) et [TP 9](tp/TP9/images/LICENSE.md), et
  `mnist/` pour le [TP 10](tp/TP10/mnist/LICENSE.md).
