# GPT-2 언어모델 구현

## 프로젝트 개요

이 프로젝트는 PyTorch를 이용해 **GPT-2 스타일의 decoder-only Transformer 언어모델**을 작게 구현한 프로젝트입니다.

Tiny Shakespeare 데이터를 사용하여 문자 단위 언어모델을 학습하고, 학습된 모델을 통해 Shakespeare 스타일의 텍스트를 생성합니다.

이 프로젝트는 ChatGPT 같은 대형 모델이 아니라, GPT-2 계열 모델의 핵심 구조를 이해하기 위한 교육용 소규모 구현입니다.

## 프로젝트 목표

이 프로젝트의 목표는 GPT-2 스타일 언어모델의 핵심 구성요소를 직접 구현하고 설명하는 것입니다.

구현된 핵심 요소는 다음과 같습니다.

- GPT-style shifted next-token dataset
- causal masked self-attention
- multi-head attention
- feedforward MLP
- GELU activation
- residual connection
- layer normalization
- stacked Transformer blocks
- language modeling head
- autoregressive text generation

## 학습 흐름과의 연결

이 프로젝트는 다음과 같은 학습 흐름을 기반으로 합니다.

1. **Bigram Language Model**  
   현재 문자 하나를 보고 다음 문자를 예측합니다.

2. **MLP Character Model**  
   고정 길이 문맥과 embedding을 이용해 다음 문자를 예측합니다.

3. **MLP on Tiny Shakespeare**  
   이름 데이터가 아닌 긴 연속 텍스트 데이터에 문자 단위 예측 구조를 적용합니다.

4. **GPT-style Dataset**  
   target을 단일 문자가 아니라 한 칸 밀린 sequence로 바꿉니다.

   ```text
   x = [t1, t2, ..., tT]
   y = [t2, t3, ..., t(T+1)]
   ```

5. **Masked Self-Attention**  
   각 위치가 이전 위치를 참고할 수 있게 하되, 미래 위치는 볼 수 없도록 causal mask를 적용합니다.

6. **GPT-2 Style Model**  
   causal multi-head attention, MLP, residual connection, layer normalization, stacked block을 결합합니다.

## 프로젝트 구조

```text
gpt2_language_model/
    main.py
    config.py
    data.py
    dataset.py
    model.py
    losses.py
    train.py
    generate.py
    requirements.txt
    README.md
    PROJECT_SUMMARY.txt
    .gitignore
```

## 주요 파일 설명

### `main.py`

학습과 텍스트 생성을 실행하는 시작 파일입니다.

실행 모드는 다음 두 가지입니다.

```bash
python main.py --mode train
python main.py --mode generate
```

### `config.py`

기본 설정값을 저장합니다.

주요 설정값:

- block size
- batch size
- embedding dimension
- attention head 수
- Transformer layer 수
- dropout
- learning rate
- training step
- generation 설정

### `data.py`

데이터 처리 기능을 담당합니다.

- Tiny Shakespeare 다운로드
- 텍스트 읽기
- 문자 단위 vocabulary 생성
- encode / decode
- train / validation 분리

### `dataset.py`

`NextTokenDataset`을 정의합니다.

각 sample은 다음과 같이 구성됩니다.

```text
x = data[i : i + block_size]
y = data[i + 1 : i + block_size + 1]
```

### `model.py`

GPT-2 스타일 모델을 정의합니다.

주요 클래스:

- `CausalSelfAttention`
- `GPT2MLP`
- `GPT2Block`
- `GPT2LanguageModel`

### `losses.py`

sequence 형태의 출력에 대한 cross entropy loss를 정의합니다.

### `train.py`

학습, 평가, 파라미터 수 계산, checkpoint 저장 함수를 포함합니다.

### `generate.py`

학습된 모델을 이용해 autoregressive 방식으로 텍스트를 생성합니다.

## 설치 방법

```bash
pip install -r requirements.txt
```

## 빠른 실행 테스트

CPU 환경에서도 빠르게 구조를 확인할 수 있도록 짧게 실행할 수 있습니다.

```bash
python main.py --mode train --epochs 1 --max-steps 20 --eval-steps 10
```

이 명령은 데이터셋, 모델, loss, 학습 루프, checkpoint 저장, 생성 과정이 정상적으로 연결되는지 확인합니다.

## 기본 학습 실행

```bash
python main.py --mode train
```

기본 모델 설정은 다음과 같습니다.

```text
block_size = 64
batch_size = 64
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.1
learning_rate = 3e-4
epochs = 5
max_steps = 200
```

학습된 checkpoint는 아래 경로에 저장됩니다.

```text
out/gpt2_char_model.pt
```

## 텍스트 생성

학습 후 다음 명령어로 텍스트를 생성할 수 있습니다.

```bash
python main.py --mode generate --start-text "ROMEO:" --max-new-tokens 400
```

선택적으로 temperature와 top-k sampling을 조절할 수 있습니다.

```bash
python main.py --mode generate --temperature 0.8 --top-k 20
```

## GPT-2 스타일 구조 설명

이 모델은 decoder-only Transformer 구조를 따릅니다.

### Token Embedding과 Position Embedding

입력 token은 다음 두 embedding의 합으로 표현됩니다.

```text
token embedding + positional embedding
```

### Causal Masked Self-Attention

attention mask는 lower triangular matrix입니다.  
따라서 각 token은 자기 자신과 이전 token만 볼 수 있고, 미래 token은 볼 수 없습니다.

이 구조는 autoregressive language modeling에서 모델이 정답을 미리 보는 것을 막기 위해 필요합니다.

### Multi-Head Attention

attention을 여러 head로 나누어 서로 다른 문맥 패턴을 학습할 수 있게 합니다.

### MLP with GELU

각 Transformer block 안에는 GELU activation을 사용하는 feedforward MLP가 포함됩니다.

### Residual Connection과 Layer Normalization

각 block은 residual connection과 layer normalization을 사용하여 여러 층을 안정적으로 쌓을 수 있게 합니다.

## 출력 형태와 Loss

모델의 출력 형태는 다음과 같습니다.

```text
(B, T, V)
```

- `B`: batch size
- `T`: sequence length
- `V`: vocabulary size

target의 형태는 다음과 같습니다.

```text
(B, T)
```

PyTorch의 cross entropy는 class dimension이 두 번째 위치에 있어야 하므로, loss 계산 전에 logits를 transpose합니다.

```python
F.cross_entropy(logits.transpose(1, 2), targets)
```

## 실행 결과 예시

학습을 실행하면 다음과 같은 형식의 출력이 나타납니다.

```text
text length: 1,115,394
vocab size: 65
train tokens: 1,003,854
validation tokens: 111,540
device: cpu
parameters: ...
starting training...
epoch 00 | train loss ... | val loss ...
saved checkpoint: out/gpt2_char_model.pt
Generated sample:
ROMEO:...
```

생성 결과의 품질은 학습 시간, 모델 크기, 사용 가능한 하드웨어에 따라 달라집니다.

## 한계

- 이 프로젝트는 교육용 소규모 구현입니다.
- BPE tokenizer가 아니라 문자 단위 tokenizer를 사용합니다.
- 실제 대형 언어모델과 성능을 비교하기 위한 프로젝트가 아닙니다.
- CPU 환경에서는 학습 시간이 오래 걸릴 수 있습니다.
- 생성 품질은 충분한 학습 시간이 확보될수록 개선됩니다.

## 결론

이 프로젝트는 GPT-2 스타일 decoder-only Transformer 언어모델의 핵심 구조를 작고 읽기 쉬운 코드로 구현한 것입니다. shifted next-token prediction, causal self-attention, multi-head attention, MLP block, residual connection, layer normalization, autoregressive generation이 하나의 흐름으로 어떻게 연결되는지 보여줍니다.
