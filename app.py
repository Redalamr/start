from flask import Flask, request, jsonify, render_template
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import numpy as np
import time
from codecarbon import EmissionsTracker
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)


#
# ============================================================================
os.environ['PYTHONHASHSEED'] = '0'
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# ============================================================================
# HARDWARE DETECTION & OPTIMIZATION CONFIG/
# we worked on this project using cuda, I don't know if it will be the same for the jury,
# that's why we added this verifications
# ============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BETTERTRANSFORMER = True
USE_TORCH_COMPILE = hasattr(torch, 'compile')
USE_FLASH_ATTENTION = DEVICE == "cuda"

print("=" * 60)
print("🚀 GreenAI Ultra-Optimized Edition - D4G 2025")
print("=" * 60)
print(f"🖥️  Device: {DEVICE.upper()}")
print(f"🔧 CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
print(f"⚡ BetterTransformer: {USE_BETTERTRANSFORMER}")
print(f"🔥 torch.compile: {USE_TORCH_COMPILE}")
print(f"✨ Flash Attention: {USE_FLASH_ATTENTION}")
print("=" * 60)

MODEL_NAME = 'EleutherAI/pythia-70m-deduped'
model_cache = {}

def load_model(optimized=False):
    cache_key = f"pythia_{'opt' if optimized else 'base'}_{DEVICE}"
    
    if cache_key in model_cache:
        return model_cache[cache_key]
    
    print(f"\n📥 Loading Pythia-70M (optimized={optimized}, device={DEVICE})...")
    start_time = time.time()
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if optimized:
        if DEVICE == "cuda":
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True
            )
            
            if USE_FLASH_ATTENTION and hasattr(model.config, 'use_flash_attention_2'):
                try:
                    model.config.use_flash_attention_2 = True
                    print("✨ Flash Attention 2 enabled")
                except:
                    pass
        else:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                low_cpu_mem_usage=True
            )
            model = torch.quantization.quantize_dynamic(
                model, 
                {torch.nn.Linear}, 
                dtype=torch.qint8
            )
            print("🔧 INT8 quantization applied (CPU)")
        
        if USE_BETTERTRANSFORMER:
            try:
                model = model.to_bettertransformer()
                print("⚡ BetterTransformer enabled")
            except Exception as e:
                print(f"⚠️  BetterTransformer not available: {e}")
        
        if USE_TORCH_COMPILE and DEVICE == "cuda":
            try:
                model = torch.compile(model, mode='reduce-overhead')
                print("🔥 torch.compile enabled")
            except Exception as e:
                print(f"⚠️  torch.compile failed: {e}")
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        model = model.to(DEVICE)
        print("📊 Baseline mode (FP32, no optimizations)")
    
    model.eval()
    
    model_cache[cache_key] = {
        'tokenizer': tokenizer,
        'model': model,
        'device': DEVICE
    }
    
    load_time = time.time() - start_time
    print(f"✅ Model loaded in {load_time:.2f}s\n")
    
    return model_cache[cache_key]

def generate_summary(text, optimized=False):
    model_data = load_model(optimized)
    tokenizer = model_data['tokenizer']
    model = model_data['model']
    device = model_data['device']
    
    text_truncated = text[:600]
    prompt = f"Summarize this text in exactly 10-15 words:\n\n{text_truncated}\n\nSummary:"
    
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        max_length=200,
        truncation=True,
        padding=False
    ).to(device)
    
    tracker = EmissionsTracker(save_to_file=False, logging_logger=None)
    tracker.start()
    start_time = time.time()
    
    with torch.no_grad():
        if optimized:
            gen_params = {
                'input_ids': inputs.input_ids,
                'max_new_tokens': 20,
                'min_new_tokens': 8,
                'do_sample': False,
                'num_beams': 1,
                'early_stopping': True,
                'use_cache': True,
                'pad_token_id': tokenizer.eos_token_id,
                'eos_token_id': tokenizer.eos_token_id,
            }
        else:
            gen_params = {
                'input_ids': inputs.input_ids,
                'max_new_tokens': 25,
                'min_new_tokens': 8,
                'do_sample': True,
                'temperature': 0.7,
                'top_k': 40,
                'top_p': 0.9,
                'repetition_penalty': 1.15,
                'use_cache': True,
                'pad_token_id': tokenizer.eos_token_id,
                'eos_token_id': tokenizer.eos_token_id,
            }
        
        outputs = model.generate(**gen_params)
    
    latency = (time.time() - start_time) * 1000
    emissions = tracker.stop()
    energy_wh = emissions * 1000 if emissions else 0
    
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "Summary:" in full_text:
        summary = full_text.split("Summary:")[-1].strip()
    else:
        summary = full_text[len(prompt):].strip()
    
    summary = summary.split('\n')[0].strip()
    summary = summary.split('.')[0].strip()
    
    words = summary.split()
    if len(words) > 15:
        summary = ' '.join(words[:15])
    elif len(words) < 5:
        key_words = text.split()[:12]
        summary = ' '.join(key_words) + "..."
    
    return summary, energy_wh, latency

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    try:
        data = request.get_json()
        text = data.get('text', '')
        optimized = data.get('optimized', False)
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        if len(text) > 4000:
            return jsonify({'error': 'Text exceeds 4000 character limit'}), 400
        
        summary, energy_wh, latency = generate_summary(text, optimized)
        
        return jsonify({
            'summary': summary,
            'energy_wh': round(energy_wh, 6),
            'latency_ms': round(latency, 2),
            'mode': 'optimized' if optimized else 'baseline',
            'device': DEVICE,
            'model': 'pythia-70m'
        })
    
    except Exception as e:
        print(f"❌ Error in /summarize: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n🌐 Starting Flask server on http://127.0.0.1:5000")
    print("📱 Web interface: http://127.0.0.1:5000")
    print("🔌 API endpoint: POST http://127.0.0.1:5000/summarize\n")
    app.run(host='127.0.0.1', port=5000, debug=False)
