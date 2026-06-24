
import streamlit as st
import torch
from model import GPT

@st.cache_resource

def load_model():

    checkpoint = torch.load('shakespeare_model.pt', map_location='cpu')
    cfg = checkpoint['config']

    model = GPT(
        vocab_size=checkpoint['vocab_size'],
        n_embd=cfg['n_embd'],
        block_size=cfg['block_size'],
        num_head=cfg['num_head'],
        n_layer=cfg['n_layer'],
        dropout=cfg['dropout'],    
        device=cfg['device'],      
    )
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    return model, checkpoint['stoi'], checkpoint['itos']

model, stoi, itos = load_model()

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])
                           
st.title('Shakespeare Generator')

prompt = st.text_area('starting prompt', value='Romeo', height=100)
max_tokens = st.slider("Tokens to generate", 100, 1000, 300)

if st.button('Generate'):
    context = torch.tensor([encode(prompt)], dtype=torch.long)

    with torch.no_grad():
        output = model.generate(context, max_new_tokens=max_tokens)

    generated = decode(output[0].tolist())
    st.text_area('Generated text', value=generated, height=400)



