import torch
import json
from pathlib import Path
from Transformer import Transformer
from training import PAD, BOS, EOS, UNK, build_vocab, clean_df, basic_tok, encode_src
import pandas as pd

class TransformerTranslator:
    def __init__(self, model_path, vocab_data_path=None):
        """
        Initialize the translator with a trained model.
        
        Args:
            model_path: Path to the saved model checkpoint
            vocab_data_path: Path to CSV data used for vocabulary building (optional if vocab files exist)
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model checkpoint
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Fix state dict keys if model was compiled during training
        state_dict = checkpoint['model_state_dict']
        if any(key.startswith('_orig_mod.') for key in state_dict.keys()):
            state_dict = {key.replace('_orig_mod.', ''): value for key, value in state_dict.items()}
            checkpoint['model_state_dict'] = state_dict
        
        # Build or load vocabularies
        if vocab_data_path:
            print("Building vocabularies from data...")
            df = pd.read_csv(vocab_data_path, nrows=500_000)
            from training import clean_df
            df = clean_df(df)
            self.en_stoi, self.en_itos = build_vocab(df['en'])
            self.fr_stoi, self.fr_itos = build_vocab(df['fr'])
        else:
            # Try to load from saved vocab files (you'd need to save these during training)
            print("⚠️  No vocab data provided. Make sure vocabularies match training data.")
            # For now, rebuild from data - in production, save vocabs during training
            df = pd.read_csv('data/en-fr.csv', nrows=500_000)
            from training import clean_df
            df = clean_df(df)
            self.en_stoi, self.en_itos = build_vocab(df['en'])
            self.fr_stoi, self.fr_itos = build_vocab(df['fr'])
        
        # Initialize model with same config as training
        src_vocab_size = len(self.en_itos)
        tgt_vocab_size = len(self.fr_itos)
        
        self.model = Transformer(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=512,
            num_heads=8,
            num_layers=6,
            d_ff=2048,
            max_seq_length=256,
            dropout=0.1,
        )
        
        # Load trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded successfully!")
        print(f" - English vocab size: {src_vocab_size}")
        print(f" - French vocab size: {tgt_vocab_size}")
        print(f" - Best training loss: {checkpoint.get('loss', 'N/A')}")

    def encode_sentence(self, sentence, stoi):
        """Encode a sentence to token indices."""
        tokens = basic_tok(sentence.lower().strip())
        return [stoi.get(token, UNK) for token in tokens] + [EOS]

    def decode_sentence(self, indices, itos):
        """Decode token indices back to sentence."""
        tokens = []
        for idx in indices:
            if idx == EOS:
                break
            if idx == PAD:
                continue
            if idx < len(itos):
                tokens.append(itos[idx])
        return ' '.join(tokens)

    def translate(self, english_sentence, max_length=50, beam_size=1):
        """
        Translate an English sentence to French.
        
        Args:
            english_sentence: Input English text
            max_length: Maximum length of translation
            beam_size: Beam search size (1 = greedy search)
        """
        print(f"\n🔤 Input: {english_sentence}")
        
        # Encode input sentence
        src_tokens = self.encode_sentence(english_sentence, self.en_stoi)
        src_tensor = torch.tensor([src_tokens], dtype=torch.long).to(self.device)
        
        with torch.no_grad():
            if beam_size == 1:
                return self._greedy_translate(src_tensor, max_length)
            else:
                return self._beam_search_translate(src_tensor, max_length, beam_size)

    def _greedy_translate(self, src_tensor, max_length):
        """Greedy decoding (simple but fast)."""
        # Start with BOS token
        tgt_tokens = [BOS]
        
        for _ in range(max_length):
            tgt_tensor = torch.tensor([tgt_tokens], dtype=torch.long).to(self.device)
            
            # Get model predictions
            logits = self.model(src_tensor, tgt_tensor)
            
            # Get the most likely next token
            next_token = logits[0, -1, :].argmax().item()
            
            tgt_tokens.append(next_token)
            
            # Stop if we hit EOS
            if next_token == EOS:
                break
        
        # Decode to text
        translation = self.decode_sentence(tgt_tokens[1:], self.fr_itos)  # Skip BOS
        print(f"Translation: {translation}")
        return translation

    def _beam_search_translate(self, src_tensor, max_length, beam_size):
        """Beam search decoding (better quality, slower)."""
        # Initialize beam with BOS token
        beams = [(0.0, [BOS])]  # (score, tokens)
        
        for _ in range(max_length):
            new_beams = []
            
            for score, tokens in beams:
                if tokens[-1] == EOS:
                    new_beams.append((score, tokens))
                    continue
                
                tgt_tensor = torch.tensor([tokens], dtype=torch.long).to(self.device)
                logits = self.model(src_tensor, tgt_tensor)
                
                # Get top k tokens
                log_probs = torch.log_softmax(logits[0, -1, :], dim=0)
                top_k = torch.topk(log_probs, beam_size)
                
                for prob, token_idx in zip(top_k.values, top_k.indices):
                    new_score = score + prob.item()
                    new_tokens = tokens + [token_idx.item()]
                    new_beams.append((new_score, new_tokens))
            
            # Keep top beam_size beams
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_size]
            
            # Check if all beams ended
            if all(tokens[-1] == EOS for _, tokens in beams):
                break
        
        # Return best beam
        best_tokens = beams[0][1][1:]  # Skip BOS
        translation = self.decode_sentence(best_tokens, self.fr_itos)
        print(f"Translation (beam={beam_size}): {translation}")
        return translation

    def interactive_mode(self):
        """Interactive translation mode."""
        print("\nInteractive Translation Mode")
        print("Type 'quit' or 'exit' to stop")
        print("Type 'beam N' to set beam search size (e.g., 'beam 3')")
        print("-" * 50)
        
        beam_size = 1
        
        while True:
            try:
                user_input = input("\n English: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if user_input.lower().startswith('beam '):
                    try:
                        beam_size = int(user_input.split()[1])
                        print(f"Beam size set to {beam_size}")
                        continue
                    except (ValueError, IndexError):
                        print("Invalid beam size. Use format: 'beam 3'")
                        continue
                
                if not user_input:
                    continue
                
                self.translate(user_input, beam_size=beam_size)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                pass

def find_latest_model():
    """Find the most recent model checkpoint."""
    model_files = list(Path('logs').glob('best_model_*.pt'))
    if not model_files:
        print("No model checkpoints found in logs/ directory")
        print("Train your model first using trainingloop.py")
        return None
    
    latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
    return str(latest_model)

if __name__ == "__main__":
    import sys
    
    # Find model file
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        model_path = find_latest_model()
        if model_path is None:
            exit(1)
    
    print(f"Loading model: {model_path}")
    
    # Initialize translator
    translator = TransformerTranslator(model_path, 'data/en-fr.csv')
    
    
    # Start interactive mode
    translator.interactive_mode()
