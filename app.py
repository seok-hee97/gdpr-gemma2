import gc
import os

import streamlit as st

from src import config
from src.inference import GDPRInference

# The evaluation's limit. Most answers of the final model are longer than the old 512 tokens
MAX_NEW_TOKENS = 1536

# Page config
st.set_page_config(page_title="GDPR Gemma Assistant", page_icon="⚖️", layout="wide")

st.title("⚖️ GDPR Compliance Assistant")
st.markdown("""
Google's **Gemma-2B-it** 모델을 기반으로 GDPR(유럽 일반 데이터 보호 규칙) 준수를 위해 특화된 AI 어시스턴트입니다.
SFT와 DPO(Direct Preference Optimization)로 파인튜닝한 연구용 모델입니다. 학습에 쓰지 않은 63문항 평가에서 최종 모델은 조항 정확성이 기본 모델보다 높았습니다. 법적 정확성은 학습 데이터와 같은 지시문으로 시작하는 질문에서만 뚜렷하게 높았고, 이전 모델들은 기본 모델보다 낮았습니다.

답변에는 잘못된 조항 번호가 포함될 수 있으며, 법률 자문이 아닙니다.
""")

# Load model (cached to avoid reloading on every rerun). A failed load raises, so it is not
# cached and the next rerun tries again.
@st.cache_resource(show_spinner=False, max_entries=1)
def get_assistant(stage):
    return GDPRInference(model_path=stage)


def release_model():
    """Free the current model before another one loads; two do not fit in 16 GB."""
    global assistant  # a callback still sees the variables of the previous run, which hold the model
    assistant = None
    get_assistant.clear()
    gc.collect()


# Mapping option to model_path. The base model and the final adapter are downloaded when they
# are missing; the older adapters are not published, so they are listed only if they are here.
model_map = {
    "DPO v3b-external (최종 모델)": "final",
    "Base (기본 모델)": "base",
}
for label, stage, path in (
    ("DPO v1 (이전 모델)", "dpo", config.DPO_MODEL_PATH),
    ("SFT v1 (지식 학습)", "sft", config.SFT_MODEL_PATH),
):
    if os.path.exists(os.path.join(path, "adapter_config.json")):
        model_map[label] = stage

# Sidebar: Model Configuration
st.sidebar.header("🛠️ 모델 설정")
model_option = st.sidebar.selectbox(
    "사용할 모델 단계를 선택하세요:", list(model_map), on_change=release_model
)
selected_stage = model_map[model_option]

# Sidebar: About Model Info
st.sidebar.divider()
st.sidebar.header("📊 Model Info")
st.sidebar.info(f"""
- **Base Model:** `{config.BASE_MODEL_NAME}`
- **Method:** QLoRA + SFT -> DPO
- **Training Stage:** {model_option}
""")

# Load the selected model
try:
    assistant = get_assistant(selected_stage)
except Exception as e:
    assistant = None
    st.error(f"⚠️ 모델 로드 실패: {type(e).__name__}: {e}")
    st.info(
        "💡 처음 실행하면 기본 모델(약 5GB)과 어댑터를 내려받습니다. .env의 HF_TOKEN, Gemma 이용 약관 동의, "
        "남은 메모리와 디스크 공간을 확인한 뒤 페이지를 새로고침하면 다시 시도합니다."
    )

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat if model stage changes
if "last_stage" not in st.session_state:
    st.session_state.last_stage = selected_stage

if st.session_state.last_stage != selected_stage:
    st.session_state.messages = []
    st.session_state.last_stage = selected_stage
    st.rerun()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("GDPR에 대해 궁금한 점을 물어보세요."):
    if assistant is None:
        st.warning("모델이 로드되지 않았습니다. 설정을 확인해 주세요.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner(f"[{model_option}] 답변 생성 중..."):
                try:
                    # As in the evaluation: own cache per question, so an answer does not
                    # depend on the questions before it
                    assistant.reset_cache()
                    answer = assistant.generate_with_stats(prompt, max_new_tokens=MAX_NEW_TOKENS)
                    response = answer["text"]
                    if answer["hit_limit"]:
                        response += f"\n\n*(답변이 최대 길이 {MAX_NEW_TOKENS:,}토큰에서 잘렸습니다.)*"
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"생성 중 오류 발생: {e}")

# Sidebar Footer
st.sidebar.divider()
st.sidebar.caption("© 2024 GDPR-Gemma Project | Powered by Google Gemma")
