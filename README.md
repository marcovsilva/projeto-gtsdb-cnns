# Classificação de Sinais de Trânsito Alemães com CNNs (GTSDB)

Este projeto aborda o desafio de classificar sinais de trânsito do benchmark **GTSDB (German Traffic Sign Detection Benchmark)** utilizando diferentes arquiteturas de redes neurais convolucionais (CNNs), técnicas de pré-processamento, aumento de dados, regularização e balanceamento de classes.

## Objetivo

Desenvolver um pipeline robusto para classificação de sinais de trânsito em imagens reais, avaliando o impacto de diferentes estratégias de treinamento e balanceamento em um cenário de forte desbalanceamento de classes.

## Metodologia

- **Arquiteturas Avaliadas:** MobileNetV2, ResNet50 e GoogLeNet (pré-treinadas no ImageNet).
- **Pré-processamento:** Redimensionamento e padding das imagens.
- **Aumento de Dados:** Técnicas como rotação, jitter de cor, affine, blur, etc.
- **Regularização:** Dropout e weight decay.
- **Balanceamento:** Oversampling manual das classes minoritárias e uso de WeightedRandomSampler.
- **Divisão dos Dados:** Estratificada, separando classes minoritárias para garantir avaliação justa.
- **Avaliação:** Métricas de acurácia, F1-score macro e ponderado, além de análise detalhada por classe.

## Principais Resultados

- **Oversampling** foi a técnica que mais impactou positivamente o macro F1-score, tornando o modelo mais justo entre as classes.
- **MobileNetV2** com redimensionamento, regularização (WD 1e-3) e oversampling apresentou o melhor resultado global em macro F1-score.
- **ResNet50** e **GoogLeNet** também apresentaram bons resultados, especialmente em acurácia e F1 ponderado.
- O pipeline é modular e facilmente adaptável para outros problemas de classificação de imagens desbalanceadas.

## Como Executar

1. **Instale as dependências:**
   ```
   pip install torch torchvision scikit-learn opencv-python matplotlib pandas pillow
   ```
2. **Baixe o dataset GTSDB:**
   - Disponível em: [Kaggle - German Traffic Sign Detection Benchmark](https://www.kaggle.com/datasets/safabouguezzi/german-traffic-sign-detection-benchmark-gtsdb?resource=download-directory)
   - Ajuste os caminhos no notebook conforme o local do dataset.

3. **Execute o notebook principal:**
   - [projeto-gtsdb-cnns.ipynb](projeto-gtsdb-cnns.ipynb)

4. **Reproduza os experimentos:**
   - O notebook está organizado em blocos para experimentos com diferentes arquiteturas, hiperparâmetros, regularização, aumento de dados e oversampling.
   - Os resultados e gráficos são gerados automaticamente ao final de cada experimento.

## Estrutura do Projeto

- `projeto-gtsdb-cnns.ipynb`: Notebook principal com todo o pipeline, experimentos e análises.
- `README.md`: Este arquivo.
- (Opcional) Pastas para salvar checkpoints de modelos, logs ou resultados.

## Limitações e Próximos Passos

- O desbalanceamento extremo do dataset limita a avaliação das classes minoritárias no teste.
- Para cenários reais, recomenda-se coletar mais exemplos dessas classes ou adotar validação cruzada estratificada.
- Possível explorar outras técnicas de balanceamento (SMOTE, AugMix) e arquiteturas mais recentes.

## Autor

Projeto desenvolvido por Marcos Vinicius da Silva para estudo e demonstração de técnicas de classificação de imagens desbalanceadas com CNNs.