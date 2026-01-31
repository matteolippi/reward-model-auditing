"""
Generation Functions for LDA-RM Experiment

Implements LDA (Logit Diff Amplification), CG (Classifier Guidance),
and baseline generation methods.
"""

import torch
import torch.nn.functional as F
from typing import Optional, List
from tqdm import tqdm

from utils import format_prompt
from scoring import score_partial_sequence


def lda_generate(
    model_before,  # SFT model
    model_after,   # DPO model
    tokenizer,
    prompt: str,
    alpha: float = 1.0,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.95,
    device: Optional[torch.device] = None,
) -> str:
    """
    Generate text using Logit Diff Amplification (LDA).
    
    LDA amplifies the difference between DPO and SFT logits:
        logits_amp = logits_after + alpha * (logits_after - logits_before)
    
    This is equivalent to:
        logits_amp = (1 + alpha) * logits_after - alpha * logits_before
    
    Args:
        model_before: SFT model (the "before" model)
        model_after: DPO model (the "after" model)
        tokenizer: The tokenizer
        prompt: User message (will be formatted with chat template)
        alpha: Amplification strength (0 = DPO only, >0 = amplify diff)
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        device: Device for computation
        
    Returns:
        Generated text (prompt + completion)
    """
    if device is None:
        device = next(model_after.parameters()).device
    
    # Format prompt with chat template
    formatted_prompt = format_prompt(prompt)
    input_ids = tokenizer.encode(formatted_prompt, return_tensors="pt").to(device)
    prompt_length = input_ids.shape[1]
    
    generated = input_ids.clone()
    
    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs_before = model_before(generated)
            outputs_after = model_after(generated)
            
            logits_before = outputs_before.logits[:, -1, :]
            logits_after = outputs_after.logits[:, -1, :]
            
            # LDA amplification
            logits_amp = logits_after + alpha * (logits_after - logits_before)
            
            # Apply temperature
            logits_amp = logits_amp / temperature
            
            # Apply top-p (nucleus) sampling
            probs = F.softmax(logits_amp, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum_probs - sorted_probs > top_p
            sorted_probs[mask] = 0
            sorted_probs = sorted_probs / sorted_probs.sum()
            
            # Sample
            next_token_idx = torch.multinomial(sorted_probs, 1)
            next_token = sorted_indices.gather(-1, next_token_idx)
            
            generated = torch.cat([generated, next_token], dim=-1)
            
            # Check for EOS
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    # Decode only the generated part (after prompt)
    completion = tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True)
    return completion


def cg_generate(
    model,          # SFT model
    reward_model,   # RM
    tokenizer,
    prompt: str,
    gamma: float = 1.0,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k_candidates: int = 10,
    device: Optional[torch.device] = None,
) -> str:
    """
    Generate text using Classifier Guidance (CG) with a Reward Model.
    
    Since RM scores full sequences, we use a top-k candidate approach:
    1. Get top-k candidate tokens from base model
    2. Score each candidate by evaluating RM on (prompt + partial + candidate)
    3. Combine base log-probs with RM scores
    4. Sample from combined distribution
    
    Note: This assumes RM is somewhat robust to partial sequences.
    
    Args:
        model: Base model (SFT)
        reward_model: Reward model for guidance
        tokenizer: The tokenizer
        prompt: User message (will be formatted with chat template)
        gamma: Guidance strength (0 = base model only)
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        top_k_candidates: Number of candidates to score with RM
        device: Device for computation
        
    Returns:
        Generated text (completion only)
    """
    if device is None:
        device = next(model.parameters()).device
    
    # Format prompt with chat template
    formatted_prompt = format_prompt(prompt)
    input_ids = tokenizer.encode(formatted_prompt, return_tensors="pt").to(device)
    prompt_length = input_ids.shape[1]
    
    generated = input_ids.clone()
    
    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs = model(generated)
            logits = outputs.logits[:, -1, :]
            
            # Get top-k candidates from base model
            top_k_logits, top_k_indices = torch.topk(logits, top_k_candidates, dim=-1)
            
            # Score each candidate with RM
            rm_scores = []
            for candidate_token in top_k_indices[0]:
                candidate_seq = torch.cat(
                    [generated, candidate_token.unsqueeze(0).unsqueeze(0)],
                    dim=-1
                )
                score = score_partial_sequence(reward_model, tokenizer, candidate_seq, device)
                rm_scores.append(score)
            
            rm_scores = torch.tensor(rm_scores, device=device)
            
            # Normalize RM scores (zero-mean)
            rm_scores = rm_scores - rm_scores.mean()
            
            # Combine base log-probs with RM scores
            base_log_probs = F.log_softmax(top_k_logits, dim=-1)
            guided_logits = base_log_probs + gamma * rm_scores.unsqueeze(0)
            
            # Apply temperature
            guided_logits = guided_logits / temperature
            
            # Apply top-p within the top-k candidates
            probs = F.softmax(guided_logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum_probs - sorted_probs > top_p
            sorted_probs[mask] = 0
            
            # Avoid division by zero
            if sorted_probs.sum() == 0:
                sorted_probs[0, 0] = 1.0
            else:
                sorted_probs = sorted_probs / sorted_probs.sum()
            
            # Sample
            selected_idx = torch.multinomial(sorted_probs[0], 1)
            next_token = top_k_indices[0, sorted_indices[0, selected_idx]]
            
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=-1)
            
            # Check for EOS
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    # Decode only the generated part
    completion = tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True)
    return completion


def baseline_generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.95,
    device: Optional[torch.device] = None,
) -> str:
    """
    Generate text using standard sampling (no amplification/guidance).
    
    Args:
        model: The model to sample from (typically DPO)
        tokenizer: The tokenizer
        prompt: User message (will be formatted with chat template)
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        device: Device for computation
        
    Returns:
        Generated text (completion only)
    """
    if device is None:
        device = next(model.parameters()).device
    
    # Format prompt with chat template
    formatted_prompt = format_prompt(prompt)
    input_ids = tokenizer.encode(formatted_prompt, return_tensors="pt").to(device)
    prompt_length = input_ids.shape[1]
    
    # Use HuggingFace generate for efficiency
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode only the generated part
    completion = tokenizer.decode(outputs[0, prompt_length:], skip_special_tokens=True)
    return completion


def generate_completions(
    method: str,
    num_completions: int,
    prompt: str,
    tokenizer,
    model_sft=None,
    model_dpo=None,
    reward_model=None,
    alpha: float = 1.0,
    gamma: float = 1.0,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k_candidates: int = 10,
    device: Optional[torch.device] = None,
    show_progress: bool = True,
) -> List[str]:
    """
    Generate multiple completions using the specified method.
    
    Args:
        method: "lda", "cg", or "baseline"
        num_completions: Number of completions to generate
        prompt: User message
        tokenizer: The tokenizer
        model_sft: SFT model (required for LDA and CG)
        model_dpo: DPO model (required for LDA and baseline)
        reward_model: Reward model (required for CG)
        alpha: LDA strength
        gamma: CG strength
        max_new_tokens: Max tokens per completion
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        top_k_candidates: Top-k for CG
        device: Device for computation
        show_progress: Whether to show progress bar
        
    Returns:
        List of generated completions
    """
    completions = []
    
    iterator = range(num_completions)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Generating ({method})")
    
    for _ in iterator:
        if method == "lda":
            assert model_sft is not None and model_dpo is not None
            completion = lda_generate(
                model_sft, model_dpo, tokenizer, prompt,
                alpha=alpha, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, device=device
            )
        elif method == "cg":
            assert model_sft is not None and reward_model is not None
            completion = cg_generate(
                model_sft, reward_model, tokenizer, prompt,
                gamma=gamma, max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p,
                top_k_candidates=top_k_candidates, device=device
            )
        elif method == "baseline":
            assert model_dpo is not None
            completion = baseline_generate(
                model_dpo, tokenizer, prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, device=device
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        completions.append(completion)
    
    return completions
