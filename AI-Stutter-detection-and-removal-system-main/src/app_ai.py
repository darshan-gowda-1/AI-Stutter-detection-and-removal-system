import streamlit as st
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from remove_stutter import remove_stutter
except ImportError as e:
    st.error(f"Failed to import modules. Error: {str(e)}")
    st.stop()

st.set_page_config(
    page_title="Stutter Remover AI (Neural)",
    layout="centered"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1f1c2c, #928dab);
        color: #ffffff;
    }
    .main-title {
        background: linear-gradient(90deg, #ff9966, #ff5e62);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-size: 3.5em;
        font-weight: bold;
        margin-bottom: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    .subtitle {
        text-align: center;
        color: #f0f0f0;
        margin-bottom: 2rem;
        font-size: 1.2em;
    }
    .stAudio {
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button {
        background: linear-gradient(90deg, #ff9966, #ff5e62);
        color: white;
        border: none;
        border-radius: 8px;
        font-size: 1.2em;
        font-weight: bold;
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(255, 94, 98, 0.4);
    }
    div[data-testid="stMetricValue"] {
        color: #ff9966;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">Stutter Remover AI</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Powered by deep <b>Wav2Vec 2.0</b> acoustic embeddings to automatically mute stuttering in real-time!</p>', unsafe_allow_html=True)

st.markdown("---")
uploaded_file = st.file_uploader("Upload an Audio File (.wav)", type=['wav'])

st.markdown("### AI Settings")
col1, col2 = st.columns(2)
with col1:
    threshold = st.slider(
        "Detection Sensitivity (Lower = More Aggressive Muting)", 
        min_value=0.10, max_value=0.99, value=0.85, step=0.05,
        help="If the AI's confidence in a stutter is higher than this value, it will mute that section of the audio."
    )
with col2:
    window_size = st.slider(
        "Mute Chunk Size (Seconds)", 
        min_value=0.2, max_value=1.5, value=0.3, step=0.1,
        help="How much audio gets muted per detection. Smaller chunks = less voice removed."
    )

if uploaded_file is not None:
    st.markdown("### Original Audio")
    st.audio(uploaded_file, format='audio/wav')
    
    if st.button(" Clean Audio with AI", use_container_width=True):
        with st.spinner("Analyzing deep acoustic features with Wav2Vec 2.0..."):
            temp_input = "temp_input.wav"
            with open(temp_input, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            temp_output = "temp_output_clean.wav"
            
            try:
                stuttered_intervals = remove_stutter(
                    input_path=temp_input, 
                    output_path=temp_output, 
                    model_path="output/best_model.pth", 
                    window_sec=window_size,
                    threshold=threshold
                )
                
                st.success("Audio cleaned successfully!")
                
                st.markdown("---")
                st.subheader(" Cleaned Audio")
                st.audio(temp_output, format='audio/wav')
                
                st.metric("Total Stutters Muted", len(stuttered_intervals))
                
                if len(stuttered_intervals) > 0:
                    st.markdown("### Muted Timestamps")
                    display_data = []
                    for i, s in enumerate(stuttered_intervals):
                        display_data.append({
                            "Stutter #": i + 1,
                            "Start Time (s)": f"{s['start']:.2f}s", 
                            "End Time (s)": f"{s['end']:.2f}s", 
                            "AI Confidence": f"{s['confidence']*100:.1f}%"
                        })
                    st.dataframe(display_data, use_container_width=True)
                else:
                    st.info("The AI didn't detect any stutters with the current threshold! If you think it missed some, try lowering the detection sensitivity slider.")
                    
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
