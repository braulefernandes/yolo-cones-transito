# Detecção de Cones de Trânsito com YOLOv8

## 1. Descrição do Projeto

Este projeto foi desenvolvido para a disciplina de **Ciência de Dados**, com foco em **Deep Learning aplicado à detecção de objetos**.

O objetivo principal foi treinar e avaliar um modelo **YOLOv8** capaz de detectar **cones de trânsito** em imagens. A classe escolhida foi considerada inédita em relação às 80 classes padrões do dataset COCO, pois o COCO possui a classe `traffic light`, mas não possui a classe `traffic cone`.

Além da avaliação quantitativa por métricas como **Precision**, **Recall** e **mAP**, o modelo também foi aplicado em imagens reais capturadas pelos integrantes do grupo, simulando um cenário externo ao dataset de treinamento.

---

## 2. Integrantes

| Nome                                   | Curso                    | Matrícula |
| -------------------------------------- | ------------------------ | --------: |
| Arthur Paraíba Cidrão                  | Ciência da Computação    |   2315035 |
| Cícero Braule Fernandes Feitoza Júnior | Ciência da Computação    |   2315719 |
| Daniel de Carvalho Moreira             | Ciência da Computação    |   2310419 |
| Eduardo Guilherme Barroso Rocha        | Ciência da Computação    |   2320477 |
| Marcello Miranda Ribeiro Gonçalves     | Engenharia da Computação |   2210732 |

---

## 3. Dataset Utilizado

O dataset utilizado foi obtido pela plataforma **Roboflow Universe**.

- **Nome do dataset:** Traffic Cones
- **Link:** https://universe.roboflow.com/yolo-4qrlm/traffic-cones-hof8h/dataset/1
- **Workspace Roboflow:** `yolo-4qrlm`
- **Projeto Roboflow:** `traffic-cones-hof8h`
- **Versão:** `1`
- **Tarefa:** Detecção de objetos
- **Classe detectada:** `traffic_cone`
- **Formato das anotações:** YOLOv8
- **Pré-processamento informado:** auto-orientação e redimensionamento para 416x416

### Divisão do dataset

| Divisão | Quantidade de imagens |
|---|---:|
| Treino | 1362 |
| Validação | 124 |
| Teste | 68 |
| **Total** | **1554** |

---

## 4. Tecnologias Utilizadas

- Python
- Google Colab
- Ultralytics
- YOLOv8
- PyTorch
- Roboflow
- Google Drive
- GitHub

---

## 5. Estrutura do Repositório

```text
yolo-cones-transito/
│
├── notebook/
│
├── imagens_reais/
│
├── resultados/
│   ├── treino/
│   ├── teste_dataset/
│   ├── teste_real/
│   └── tabelas/
│
├── README.md
└── .gitignore
```

---

## 6. Como Executar o Projeto

### 6.1. Abrir o notebook

Abra o arquivo:

```text
notebook/yolo_cones_transito.ipynb
```

Recomenda-se executar o notebook no **Google Colab**.

### 6.2. Ativar GPU

No Google Colab, acesse:

```text
Ambiente de execução > Alterar tipo de ambiente de execução > GPU T4
```

### 6.3. Configurar a API Key do Roboflow

Para não expor a chave no GitHub, utilize o **Colab Secrets**:

```text
Menu lateral esquerdo > Secrets > Add new secret
Name: ROBOFLOW_API_KEY
Value: sua chave do Roboflow
```

Depois, ative o acesso do notebook ao secret.

### 6.4. Instalar dependências

O próprio notebook instala as principais dependências:

```python
!pip install -q ultralytics roboflow pandas
```

### 6.5. Executar o treinamento

O treinamento foi realizado com os seguintes hiperparâmetros:

```python
modelo_base = "yolov8s.pt"
epochs = 75
imgsz = 416
batch = 16
patience = 15
```

Caso ocorra erro de memória CUDA, recomenda-se reduzir o `batch` para `8` ou `4`.

---

## 7. Métricas Obtidas

| Conjunto | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Validação | 0.8896 | 0.8366 | 0.9058 | 0.5318 |
| Teste | 0.8238 | 0.7552 | 0.7942 | 0.4364 |

### Interpretação das métricas

O modelo apresentou bom desempenho no conjunto de validação, com `mAP@0.5` acima de 0.90. No conjunto de teste, o desempenho foi menor, mas ainda consistente, indicando que o modelo consegue generalizar para imagens não vistas durante o treinamento.

A diferença entre validação e teste pode estar relacionada à menor quantidade de imagens no conjunto de teste e à variação visual dos cones, como distância, iluminação, ângulo da câmera e tamanho dos objetos na imagem.

---

## 8. Resultados do Treinamento

### 8.1. Gráficos de Treinamento

O arquivo `results.png` apresenta a evolução das perdas e métricas durante as épocas de treinamento.

![Gráficos de treinamento](resultados/treino/results.png)

### 8.2. Matriz de Confusão

A matriz de confusão mostra o comportamento do modelo em relação à classe detectada.

![Matriz de confusão](resultados/treino/confusion_matrix.png)

### 8.3. Distribuição das Labels

O arquivo `labels.jpg` apresenta informações visuais sobre as anotações do dataset, como distribuição das caixas delimitadoras e concentração das labels nas imagens.

![Distribuição das labels](resultados/treino/labels.jpg)

### 8.4. Exemplo de Batch de Treinamento

A imagem abaixo mostra um lote utilizado durante o treinamento, com as anotações do dataset.

![Batch de treinamento](resultados/treino/train_batch0.jpg)

### 8.5. Exemplo de Predição na Validação

A imagem abaixo mostra uma predição realizada pelo modelo durante a etapa de validação.

![Predição na validação](resultados/treino/val_batch0_pred.jpg)

---

## 9. Predições no Conjunto de Teste

As imagens abaixo representam exemplos de predições realizadas no conjunto de teste do próprio dataset.

| Predições no teste |
|---|
| ![Predição no teste](resultados/teste_dataset/024c7e16cc3d418fbd07712eddbb0fb1_jpg.rf.1e3ffff20879e473d73ea0e810b9b04f.jpg) |
| ![Predição no teste](resultados/teste_dataset/037e0439e04d4c73887c7db80b27d76c_jpg.rf.25e30198caf9fc2123bbbf9ae9d2caa2.jpg) |
| ![Predição no teste](resultados/teste_dataset/06d445feb4d14b9e82f15008c45c724a_jpg.rf.be66b9c5df09ede469e0848f1faddfd6.jpg) |
| ![Predição no teste](resultados/teste_dataset/0f8a6343b13f42938fe778f42445bdbc_jpg.rf.2ac029ea4455d02f0b5805e3594c5821.jpg) |
| ![Predição no teste](resultados/teste_dataset/102_jpg.rf.218903f7d377248539fd32416e703cd8.jpg) |
| ![Predição no teste](resultados/teste_dataset/108_jpg.rf.c093242a9f2ae94d64a6e160ef187cad.jpg) |

---

## 10. Predições em Imagens Reais

As imagens abaixo foram capturadas pelos integrantes do grupo e utilizadas para avaliar o comportamento do modelo em um cenário real externo ao dataset.

| Imagem Original | Predição do Modelo |
|---|---|
| ![Original 1](imagens_reais/cone%20%281%29.jpeg) | ![Predição 1](resultados/teste_real/cone%20%281%29.jpg) |
| ![Original 2](imagens_reais/cone%20%282%29.jpeg) | ![Predição 2](resultados/teste_real/cone%20%282%29.jpg) |
| ![Original 3](imagens_reais/cone%20%283%29.jpeg) | ![Predição 3](resultados/teste_real/cone%20%283%29.jpg) |
| ![Original 4](imagens_reais/cone%20%284%29.jpeg) | ![Predição 4](resultados/teste_real/cone%20%284%29.jpg) |
| ![Original 5](imagens_reais/cone%20%285%29.jpeg) | ![Predição 5](resultados/teste_real/cone%20%285%29.jpg) |
| ![Original 6](imagens_reais/cone%20%286%29.jpeg) | ![Predição 6](resultados/teste_real/cone%20%286%29.jpg) |
| ![Original 7](imagens_reais/cone%20%287%29.jpeg) | ![Predição 7](resultados/teste_real/cone%20%287%29.jpg) |
| ![Original 8](imagens_reais/cone%20%288%29.jpeg) | ![Predição 8](resultados/teste_real/cone%20%288%29.jpg) |
| ![Original 9](imagens_reais/cone%20%289%29.jpeg) | ![Predição 9](resultados/teste_real/cone%20%289%29.jpg) |
| ![Original 10](imagens_reais/cone%20%2810%29.jpeg) | ![Predição 10](resultados/teste_real/cone%20%2810%29.jpg) |
| ![Original 11](imagens_reais/cone%20%2811%29.jpeg) | ![Predição 11](resultados/teste_real/cone%20%2811%29.jpg) |
| ![Original 12](imagens_reais/cone%20%2812%29.jpeg) | ![Predição 12](resultados/teste_real/cone%20%2812%29.jpg) |
| ![Original 13](imagens_reais/cone%20%2813%29.jpeg) | ![Predição 13](resultados/teste_real/cone%20%2813%29.jpg) |
| ![Original 14](imagens_reais/cone%20%2814%29.jpeg) | ![Predição 14](resultados/teste_real/cone%20%2814%29.jpg) |
| ![Original 15](imagens_reais/cone%20%2815%29.jpeg) | ![Predição 15](resultados/teste_real/cone%20%2815%29.jpg) |

---

## 11. Pesos do Modelo

Os pesos do modelo treinado foram salvos no Google Drive, pois arquivos `.pt` podem ser grandes para serem armazenados diretamente no GitHub.

- `best.pt`: modelo com melhor desempenho durante o treinamento, utilizado para as predições finais.
- `last.pt`: modelo salvo na última época do treinamento, útil para retomar ou continuar o treinamento posteriormente.

Neste projeto, o arquivo utilizado para gerar as predições finais foi o `best.pt`.

### Links dos pesos treinados

- [Baixar best.pt](https://drive.google.com/file/d/1TuMiCFhB4H-vHU8RfQMCs06Ibhl4KIvH/view?usp=drive_link)
- [Baixar last.pt](https://drive.google.com/file/d/1I9kUgVHd73nWioSd2bF-HgJqtk_w4VvP/view?usp=drive_link)

### Como carregar o modelo treinado

```python
from ultralytics import YOLO

model = YOLO("best.pt")

results = model.predict(
    source="imagens_reais/cone (1).jpeg",
    conf=0.25,
    save=True
)
```

---

## 12. Análise dos Resultados

O modelo conseguiu detectar cones de trânsito em diferentes imagens, tanto no conjunto de teste quanto em imagens reais capturadas pelo grupo.

Os resultados indicam que o modelo aprendeu características visuais importantes dos cones, como cor, formato e presença em diferentes cenários. A métrica `mAP@0.5` apresentou desempenho satisfatório, especialmente na validação.

Entretanto, o desempenho no conjunto de teste foi inferior ao da validação. Isso indica que o modelo ainda pode ter dificuldades em alguns cenários, principalmente quando os cones aparecem:

- pequenos na imagem;
- muito distantes da câmera;
- parcialmente ocultos;
- com baixa iluminação;
- em ângulos diferentes dos exemplos mais comuns do dataset.

Essas limitações são esperadas em tarefas de detecção de objetos quando há variação entre o dataset de treinamento e as imagens reais utilizadas para teste.

---

## 13. Conclusão

O projeto demonstrou a aplicação prática do YOLOv8 em uma tarefa de detecção de objetos com classe inédita. A partir de um dataset rotulado, foi possível treinar, avaliar e aplicar o modelo em imagens reais.

O modelo apresentou resultados satisfatórios, principalmente considerando o uso de um modelo leve da família YOLOv8 e a quantidade limitada de imagens no conjunto de teste.

Como melhorias futuras, recomenda-se:

- aumentar a quantidade de imagens reais no treinamento;
- incluir mais variações de iluminação, distância e ângulo;
- testar modelos maiores, como `yolov8m.pt`;
- realizar novos ajustes de hiperparâmetros;
- expandir o conjunto de teste para uma avaliação mais robusta.
