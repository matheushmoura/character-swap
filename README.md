# Character Swap

Character swap em vídeo usando o modelo **Wan 2.2 Animate** (`Wan-AI/Wan2.2-Animate-14B`), com conversão de voz opcional via **ElevenLabs Speech-to-Speech**.

## Modos de vídeo

| Modo | Descrição |
|---|---|
| `replace` | Substitui o personagem do vídeo pelo da imagem de referência, mantendo movimentos, cena e câmera |
| `animate` | Anima a imagem de referência com os movimentos do vídeo de entrada |

---

## Setup

> **Ubuntu/Debian (Python 3.12+):** o pip bloqueia instalações globais por padrão (PEP 668).
> Todo o setup deve ser feito dentro de um **virtualenv**.

### 1. Criar e ativar o virtualenv
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> A partir daqui, todos os comandos `pip` e `python` usam o ambiente isolado.
> Para desativar depois: `deactivate`.

### 2. Clonar o repo oficial do Wan2.2
```bash
git clone https://github.com/Wan-Video/Wan2.2 ./wan_repo
```

### 3. Instalar torch primeiro
`flash_attn` (dependência do wan_repo) precisa do torch instalado **antes** de compilar.
Instale torch separadamente como primeiro passo:

```bash
pip install torch torchvision torchaudio
```

### 4. Instalar as dependências do wan_repo (sem flash_attn)
`flash_attn` não tem wheel pré-compilado para Python 3.12+ e falha ao compilar do zero na maioria dos ambientes. Instale o restante ignorando-o — o Wan2.2 detecta sua ausência e desativa a otimização automaticamente:

```bash
grep -v 'flash.attn' wan_repo/requirements.txt | pip install -r /dev/stdin
```

> Se quiser tentar instalar `flash_attn` mesmo assim (requer CUDA toolkit e g++):
> `pip install flash_attn --no-build-isolation`

### 5. Baixar os pesos do modelo
```bash
pip install huggingface_hub
huggingface-cli download Wan-AI/Wan2.2-Animate-14B --local-dir ./weights
```

> O modelo tem ~28GB. O `process_checkpoint` ficará em `./weights/process_checkpoint`.

### 6. Instalar as dependências do projeto
```bash
pip install -r requirements.txt
```

### 5. (Opcional) Instalar ffmpeg — necessário para o voice changer
```bash
# Ubuntu/Debian (instalação global, fora do venv)
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

---

## Uso

### Replace mode (padrão)
```bash
python run.py \
  --video input.mp4 \
  --reference character.jpg \
  --output result.mp4 \
  --mode replace \
  --wan-repo ./wan_repo \
  --process-checkpoint ./weights/process_checkpoint
```

### Animate mode
```bash
python run.py \
  --video motion.mp4 \
  --reference character.jpg \
  --output animated.mp4 \
  --mode animate \
  --wan-repo ./wan_repo \
  --process-checkpoint ./weights/process_checkpoint
```

### Com conversão de voz (ElevenLabs S2S)
```bash
python run.py \
  --video input.mp4 \
  --reference character.jpg \
  --output result.mp4 \
  --mode replace \
  --wan-repo ./wan_repo \
  --process-checkpoint ./weights/process_checkpoint \
  --voice-id "nPczCjzI2devNBz1zQrb" \
  --elevenlabs-api-key "sua_chave_aqui"
```

A chave também pode ser passada via variável de ambiente (recomendado):
```bash
export ELEVENLABS_API_KEY="sua_chave_aqui"

python run.py ... --voice-id "nPczCjzI2devNBz1zQrb"
```

### Reutilizar preprocessing
O preprocessing é a etapa mais demorada. Para rodar várias vezes com o mesmo vídeo, salve os resultados na primeira execução e reutilize nas seguintes:

```bash
# Primeira vez: salva o preprocessing
python run.py \
  --video input.mp4 \
  --reference character.jpg \
  --output result.mp4 \
  --mode replace \
  --wan-repo ./wan_repo \
  --process-checkpoint ./weights/process_checkpoint \
  --preprocess-dir ./preprocess_results

# Próximas vezes: pula o preprocessing
python run.py \
  --video input.mp4 \
  --reference character.jpg \
  --output result.mp4 \
  --mode replace \
  --preprocess-dir ./preprocess_results \
  --skip-preprocess
```

---

## Uso programático (Python API)

Além do CLI, as classes podem ser usadas diretamente no código.

### Só character swap (sem voz)

```python
from character_swap import CharacterSwap

swapper = CharacterSwap(
    model_id="Wan-AI/Wan2.2-Animate-14B-Diffusers",
    process_checkpoint="./weights/process_checkpoint",
    wan_repo_path="./wan_repo",
)

swapper.swap(
    video_path="input.mp4",
    reference_image_path="character.jpg",
    output_path="result.mp4",
    mode="replace",          # ou "animate"
    seed=42,
)
```

### Character swap + voice changer

```python
from character_swap import CharacterSwap, VoiceChanger

# 1. Gera o vídeo com o personagem trocado
swapper = CharacterSwap(
    process_checkpoint="./weights/process_checkpoint",
    wan_repo_path="./wan_repo",
)
swapper.swap(
    video_path="input.mp4",
    reference_image_path="character.jpg",
    output_path="result.mp4",
    mode="replace",
)

# 2. Converte a voz do vídeo gerado
changer = VoiceChanger(
    voice_id="nPczCjzI2devNBz1zQrb",
    api_key="sua_chave",          # ou use a env ELEVENLABS_API_KEY
    stability=0.5,
    similarity_boost=0.75,
)
changer.process_video("result.mp4", "result_with_voice.mp4")
```

### Só conversão de voz (sem character swap)

`VoiceChanger` pode ser usado de forma independente em qualquer vídeo ou arquivo de áudio:

```python
from character_swap import VoiceChanger

changer = VoiceChanger(voice_id="nPczCjzI2devNBz1zQrb")

# Em cima de um vídeo existente
changer.process_video("qualquer_video.mp4", "saida.mp4")

# Em cima de um arquivo de áudio
changer.process_audio("voz_original.mp3", "voz_convertida.mp3")
```

### Tratamento de erros

```python
from character_swap import (
    VoiceChanger,
    VoiceChangerAuthError,
    VoiceChangerRateLimitError,
    VoiceChangerAudioError,
    VoiceChangerError,
)

changer = VoiceChanger(voice_id="...")

try:
    changer.process_video("input.mp4", "output.mp4")
except VoiceChangerAuthError:
    print("Chave de API inválida ou expirada.")
except VoiceChangerRateLimitError:
    print("Rate limit atingido. Tente novamente em alguns instantes.")
except VoiceChangerAudioError:
    print("Áudio inválido ou vídeo sem faixa de áudio.")
except VoiceChangerError as e:
    print(f"Erro inesperado na API: {e}")
```

---

## Estrutura do projeto

```
character-swap/
├── character_swap/
│   ├── __init__.py      # exports: CharacterSwap, VoiceChanger, erros
│   ├── model.py         # classe CharacterSwap (Wan 2.2 Animate)
│   └── voice.py         # classe VoiceChanger (ElevenLabs S2S)
├── run.py               # CLI
├── requirements.txt
└── README.md
```

---

## Como obter um voice_id no ElevenLabs

1. Acesse [elevenlabs.io/voice-library](https://elevenlabs.io/voice-library)
2. Encontre ou clone a voz desejada
3. Clique na voz → **"Use"** → copie o **Voice ID** exibido na aba API

Ou liste suas vozes diretamente pelo SDK:
```python
from elevenlabs.client import ElevenLabs

client = ElevenLabs(api_key="sua_chave")
for v in client.voices.get_all().voices:
    print(v.voice_id, v.name)
```

> O modelo padrão `eleven_multilingual_sts_v2` suporta PT-BR e outros 28 idiomas.

---

## Argumentos

### Vídeo
| Argumento | Padrão | Descrição |
|---|---|---|
| `--video` / `-v` | — | Vídeo de entrada |
| `--reference` / `-r` | — | Imagem de referência do personagem |
| `--output` / `-o` | — | Caminho do vídeo de saída (.mp4) |
| `--mode` / `-m` | `replace` | `replace` ou `animate` |
| `--wan-repo` | — | Caminho do repo clonado `Wan-Video/Wan2.2` |
| `--process-checkpoint` | — | Caminho do `process_checkpoint` nos pesos |
| `--preprocess-dir` | `<output_dir>/preprocess_results` | Diretório para salvar/ler o preprocessing |
| `--skip-preprocess` | `false` | Pula o preprocessing (requer `--preprocess-dir`) |
| `--resolution` | `1280 720` | Resolução de saída (`WIDTH HEIGHT`) |
| `--prompt` / `-p` | `People in the video are doing actions.` | Prompt de texto |
| `--steps` | `20` | Número de passos de denoising |
| `--guidance-scale` | `1.0` | Guidance scale |
| `--segment-frame-length` | `77` | Frames por segmento de inferência |
| `--seed` | — | Seed para reprodutibilidade |
| `--device` | auto | `cuda` ou `cpu` |

### Voice Changer (ElevenLabs S2S)
| Argumento | Padrão | Descrição |
|---|---|---|
| `--voice-id` | — | Voice ID alvo. Omitir desativa o voice changer |
| `--elevenlabs-api-key` | `ELEVENLABS_API_KEY` env | Chave da API ElevenLabs |
| `--voice-model` | `eleven_multilingual_sts_v2` | Modelo S2S do ElevenLabs |
| `--voice-stability` | `0.5` | Estabilidade da voz (0.0–1.0) |
| `--voice-similarity` | `0.75` | Similaridade com a voz alvo (0.0–1.0) |
| `--voice-style` | `0.0` | Exagero de estilo (0.0–1.0) |

---

## O que acontece internamente

1. **Preprocessing** — extrai `src_pose.mp4` e `src_face.mp4` do vídeo. No modo `replace`, extrai também `src_bg.mp4` e `src_mask.mp4`
2. **Inferência** — roda o `WanAnimatePipeline` condicionado na imagem de referência e nos dados extraídos
3. **Exportação** — salva o vídeo de saída
4. **Voice swap** *(opcional)* — extrai o áudio do vídeo gerado, converte via ElevenLabs S2S e mescla de volta ao vídeo. Se falhar, o vídeo original é preservado com um aviso

---

## Erros do Voice Changer

| Erro | Causa | Solução |
|---|---|---|
| `VoiceChangerAuthError` | Chave inválida ou expirada | Verifique em [elevenlabs.io/app/settings/api-keys](https://elevenlabs.io/app/settings/api-keys) |
| `VoiceChangerRateLimitError` | Rate limit da API atingido | Aguarde e tente novamente, ou faça upgrade do plano |
| `VoiceChangerAudioError` | Vídeo sem áudio ou formato inválido | Certifique-se de que o vídeo tem faixa de áudio |
