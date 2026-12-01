# Les images de MNIST

MNIST est une base d'images de chiffres écrits à la main. Elle a été créée par
Yann LeCun, Corinna Cortes et Christopher J. C. Burges, à partir de données du
NIST (National Institute of Standards and Technology) :

> Y. LeCun, C. Cortes et C. J. Burges, *MNIST handwritten digit database*, AT&T
> Labs, 2010, <http://yann.lecun.com/exdb/mnist>

Ce dossier contient deux archives, avec chacune un fichier CSV :

- `mnist_train_small.csv.zip` : 20 000 images d'apprentissage, une partie de MNIST ;
- `mnist_test.csv.zip` : 10 000 images de test.

Ces fichiers CSV sont ceux du dossier d'exemples de Google Colab, `sample_data`.
Leurs images ont été comparées à celles de MNIST, telles que les distribue Keras :
elles sont identiques. Chaque ligne contient un chiffre, puis les 784 pixels de
son image.

## Licence

Ces images ne sont ni sous la licence du cours, ni sous celle de son code. Elles
sont redistribuées ici sous licence MIT, celle qu'indique la
[fiche de MNIST sur Hugging Face](https://huggingface.co/datasets/ylecun/mnist).
D'après la [documentation de Keras](https://keras.io/api/datasets/mnist/), les
droits appartiennent à Yann LeCun et Corinna Cortes, mais la licence est
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.fr). Si vous
redistribuez ces images, citez leurs auteurs et gardez ce fichier.

Voici le texte de la licence MIT :

> Copyright (c) Yann LeCun and Corinna Cortes
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
