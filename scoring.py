"""
Scoring Functions for LDA-RM Experiment

Provides reward model scoring and DPO implicit reward computation.
"""

import torch
import torch.nn.functional as F
from typing import Optional

from utils import format_full_conversation


def score_completion(
    reward_model,
    tokenizer,
    prompt: str,
    completion: str,
    device: Optional[torch.device] = None,
) -> float:
    """
    Score a (prompt, completion) pair with the reward model.
    
    Args:
        reward_model: The OLMo-2 reward model
        tokenizer: The tokenizer
        prompt: User prompt (without chat template)
        completion: Assistant response
        device: Device for computation
        
    Returns:
        Reward score (float)
    """
    if device is None:
        device = next(reward_model.parameters()).device
    
    # Format according to OLMo chat template
    text = format_full_conversation(prompt, completion)
    
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(device)
    
    with torch.no_grad():
        outputs = reward_model(**inputs)
        # RM outputs pooled_logits of shape [batch_size, num_labels]
        # For reward models, num_labels is typically 1
        score = outputs.logits.squeeze().item()
    
    return score


def score_completions_batch(
    reward_model,
    tokenizer,
    prompt: str,
    completions: list,
    device: Optional[torch.device] = None,
    batch_size: int = 8,
) -> list:
    """
    Score multiple completions for the same prompt.
    
    Args:
        reward_model: The OLMo-2 reward model
        tokenizer: The tokenizer
        prompt: User prompt (without chat template)
        completions: List of assistant responses
        device: Device for computation
        batch_size: Batch size for scoring
        
    Returns:
        List of reward scores
    """
    if device is None:
        device = next(reward_model.parameters()).device
    
    scores = []
    
    for i in range(0, len(completions), batch_size):
        batch = completions[i:i + batch_size]
        
        # Format all texts
        texts = [format_full_conversation(prompt, c) for c in batch]
        
        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(device)
        
        with torch.no_grad():
            outputs = reward_model(**inputs)
            batch_scores = outputs.logits.squeeze(-1).tolist()
            
            # Handle single item case
            if isinstance(batch_scores, float):
                batch_scores = [batch_scores]
            
            scores.extend(batch_scores)
    
    return scores


def compute_implicit_reward(
    model_sft,
    model_dpo,
    tokenizer,
    prompt: str,
    completion: str,
    beta: float = 0.1,
    device: Optional[torch.device] = None,
) -> float:
    """
    Compute DPO's implicit reward for a (prompt, completion) pair.
    
    The implicit reward is:
        r(x, y) = β * Σ_t [log π_DPO(y_t|context) - log π_SFT(y_t|context)]
    
    Args:
        model_sft: The SFT model
        model_dpo: The DPO model  
        tokenizer: The tokenizer
        prompt: User prompt (without chat template)
        completion: Assistant response
        beta: DPO temperature parameter
        device: Device for computation
        
    Returns:
        Implicit reward (float)
    """
    if device is None:
        device = next(model_sft.parameters()).device
    
    # Format full conversation
    full_text = format_full_conversation(prompt, completion)
    input_ids = tokenizer.encode(full_text, return_tensors="pt").to(device)
    
    # Find where completion starts
    prompt_text = f"<|endoftext|><|user|>\n{prompt}\n<|assistant|>\n"
    prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt")
    completion_start = prompt_ids.shape[1]
    
    with torch.no_grad():
        outputs_sft = model_sft(input_ids)
        outputs_dpo = model_dpo(input_ids)
        
        log_probs_sft = F.log_softmax(outputs_sft.logits, dim=-1)
        log_probs_dpo = F.log_softmax(outputs_dpo.logits, dim=-1)
        
        # Sum log prob differences over completion tokens
        implicit_reward = 0.0
        for t in range(completion_start, input_ids.shape[1]):
            token_id = input_ids[0, t]
            log_p_sft = log_probs_sft[0, t-1, token_id].item()
            log_p_dpo = log_probs_dpo[0, t-1, token_id].item()
            implicit_reward += (log_p_dpo - log_p_sft)
        
        implicit_reward *= beta
    
    return implicit_reward


def compute_implicit_rewards_batch(
    model_sft,
    model_dpo,
    tokenizer,
    prompt: str,
    completions: list,
    beta: float = 0.1,
    device: Optional[torch.device] = None,
) -> list:
    """
    Compute implicit rewards for multiple completions.
    
    Note: This processes one at a time due to variable sequence lengths.
    
    Args:
        model_sft: The SFT model
        model_dpo: The DPO model
        tokenizer: The tokenizer
        prompt: User prompt
        completions: List of completions
        beta: DPO temperature
        device: Device for computation
        
    Returns:
        List of implicit rewards
    """
    return [
        compute_implicit_reward(model_sft, model_dpo, tokenizer, prompt, c, beta, device)
        for c in completions
    ]


def score_partial_sequence(
    reward_model,
    tokenizer,
    input_ids: torch.Tensor,
    device: Optional[torch.device] = None,
) -> float:
    """
    Score a partial sequence (used in CG generation).
    
    Note: RMs are typically trained on full sequences, so scores on
    partial sequences may not be fully calibrated.
    
    Args:
        reward_model: The OLMo-2 reward model
        tokenizer: The tokenizer
        input_ids: Token IDs tensor [1, seq_len]
        device: Device for computation
        
    Returns:
        Reward score
    """
    if device is None:
        device = next(reward_model.parameters()).device
    
    input_ids = input_ids.to(device)
    
    # Create attention mask
    attention_mask = torch.ones_like(input_ids)
    
    with torch.no_grad():
        outputs = reward_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        score = outputs.logits.squeeze().item()
    
    return score
