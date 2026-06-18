# Reconhecimento de Moedas com Visão Computacional

Projeto desenvolvido para a disciplina **Visão Computacional**, ministrada pelo professor **Daniel Tenório**, na **Universidade Federal de Alagoas (UFAL) – Campus Arapiraca (Sede)**.

O objetivo deste trabalho é implementar um algoritmo capaz de identificar e classificar moedas brasileiras por meio de técnicas de processamento digital de imagens e reconhecimento de padrões. Além das moedas de 5, 10, 25 e 50 centavos e de 1 real, o sistema também é capaz de identificar imagens que não correspondem a moedas, classificando-as como **não-moeda**.

---

## Objetivo

Desenvolver uma solução computacional para reconhecimento automático de moedas a partir de imagens, aplicando conceitos estudados na área de Visão Computacional, como:

- Pré-processamento de imagens;
- Segmentação por limiarização de Otsu;
- Extração de contornos;
- Descritores de textura utilizando **Local Binary Pattern (LBP)**;
- Comparação entre características através da similaridade do cosseno;
- Classificação automática das imagens.

---

## Tecnologias Utilizadas

- Python 3
- OpenCV
- NumPy
- Scikit-Image
- Scikit-Learn

---

## Estrutura do Projeto

```
identificar-moedas/
│
├── identificar-moedas.py          # Código principal
├── README.md
│
├── moedas_imagens/                # Base de imagens utilizadas
│   ├── 01.png
│   ├── 02.png
│   └── ...
│
└── resultados_classificacao/      # Pasta onde são armazenados os resultados
```

---

## Funcionamento do Algoritmo

O processo de reconhecimento é realizado em cinco etapas:

1. **Leitura das imagens do conjunto de dados;**
2. **Conversão para escala de cinza e binarização utilizando o método de Otsu;**
3. **Extração do maior contorno da imagem;**
4. **Extração de características de textura através do Local Binary Pattern (LBP);**
5. **Comparação das características utilizando similaridade do cosseno e classificação da imagem.**

As imagens são classificadas nas categorias:

- 5 centavos;
- 10 centavos;
- 25 centavos;
- 50 centavos;
- 1 real;
- Não-moeda.

---

## Como Executar

### Instalação das dependências

```bash
pip install opencv-python numpy scikit-image scikit-learn
```

### Execução

```bash
python identificar-moedas.py
```

Os resultados da classificação serão armazenados automaticamente na pasta:

```text
resultados_classificacao/
```

---

## Equipe

### Geovane Ventura Silva
GitHub: https://github.com/GeovaneVentura

### Jhony Wictor do Nascimento Santos
GitHub: https://github.com/jhonywsantos

### Liedson dos Santos
GitHub: https://github.com/Liedson1

### Lucas Rosendo de Farias
GitHub: https://github.com/LucaRosendo

---

## Informações Acadêmicas

**Disciplina:** Visão Computacional  
**Professor:** Daniel Tenório  
**Instituição:** Universidade Federal de Alagoas – Campus Arapiraca (Sede)

---

## Finalidade

Este projeto possui caráter acadêmico e foi desenvolvido com o intuito de consolidar os conhecimentos relacionados ao Processamento Digital de Imagens e à Visão Computacional, explorando técnicas de extração de características e classificação de objetos em imagens.
