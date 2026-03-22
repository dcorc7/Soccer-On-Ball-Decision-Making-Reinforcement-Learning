"""
Analyze IQL training progress from logs and checkpoints.
"""
import re
import matplotlib.pyplot as plt
from pathlib import Path


def parse_training_log(log_path="iql_soccer_training.log"):
    """Parse training log to extract metrics."""
    metrics = {
        'iteration': [],
        'policy_loss': [],
        'vf_loss': [],
        'grad_gnorm': [],
        'vf_explained_var': [],
        'steps_trained': [],
    }
    
    with open(log_path, 'r') as f:
        current_iter = None
        for line in f:
            # Match iteration number
            iter_match = re.search(r'Iteration (\d+)/(\d+):', line)
            if iter_match:
                current_iter = int(iter_match.group(1))
                metrics['iteration'].append(current_iter)
            
            # Match policy loss
            if 'Policy Loss:' in line and current_iter:
                loss_match = re.search(r'Policy Loss: ([\d.]+)', line)
                if loss_match:
                    metrics['policy_loss'].append(float(loss_match.group(1)))
            
            # Match value loss
            if 'Value Loss:' in line and current_iter:
                loss_match = re.search(r'Value Loss: ([\d.]+)', line)
                if loss_match:
                    metrics['vf_loss'].append(float(loss_match.group(1)))
            
            # Match gradient norm
            if 'Gradient Norm:' in line and current_iter:
                grad_match = re.search(r'Gradient Norm: ([\d.]+)', line)
                if grad_match:
                    metrics['grad_gnorm'].append(float(grad_match.group(1)))
            
            # Match explained variance
            if 'Value Explained Variance:' in line and current_iter:
                var_match = re.search(r'Value Explained Variance: ([-\d.]+)', line)
                if var_match:
                    metrics['vf_explained_var'].append(float(var_match.group(1)))
            
            # Match steps trained
            if 'Steps Trained:' in line and current_iter:
                steps_match = re.search(r'Steps Trained: ([\d.]+)', line)
                if steps_match:
                    metrics['steps_trained'].append(float(steps_match.group(1)))
    
    return metrics


def plot_training_metrics(metrics, save_path="data/training_pics/iql_training_progress.png"):
    """Plot training metrics to visualize learning."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('IQL Training Progress', fontsize=16, fontweight='bold')
    
    # Policy Loss
    if metrics['policy_loss']:
        axes[0, 0].plot(metrics['iteration'][:len(metrics['policy_loss'])], 
                       metrics['policy_loss'], 'b-', linewidth=2, marker='o', markersize=4)
        axes[0, 0].set_title('Policy Loss (Lower is Better)', fontweight='bold')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add trend line
        if len(metrics['policy_loss']) > 1:
            z = np.polyfit(range(len(metrics['policy_loss'])), metrics['policy_loss'], 1)
            p = np.poly1d(z)
            axes[0, 0].plot(metrics['iteration'][:len(metrics['policy_loss'])], 
                           p(range(len(metrics['policy_loss']))), 
                           "r--", alpha=0.8, linewidth=2, label=f'Trend: {z[0]:.4f}x + {z[1]:.4f}')
            axes[0, 0].legend()
    
    # Value Loss
    if metrics['vf_loss']:
        axes[0, 1].plot(metrics['iteration'][:len(metrics['vf_loss'])], 
                       metrics['vf_loss'], 'g-', linewidth=2, marker='s', markersize=4)
        axes[0, 1].set_title('Value Function Loss', fontweight='bold')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Gradient Norm
    if metrics['grad_gnorm']:
        axes[1, 0].plot(metrics['iteration'][:len(metrics['grad_gnorm'])], 
                       metrics['grad_gnorm'], 'r-', linewidth=2, marker='^', markersize=4)
        axes[1, 0].set_title('Gradient Norm', fontweight='bold')
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Norm')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Value Explained Variance
    if metrics['vf_explained_var']:
        axes[1, 1].plot(metrics['iteration'][:len(metrics['vf_explained_var'])], 
                       metrics['vf_explained_var'], 'm-', linewidth=2, marker='D', markersize=4)
        axes[1, 1].set_title('Value Explained Variance (Higher is Better)', fontweight='bold')
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Explained Variance')
        axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Ensure output directory exists
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training progress plot saved to: {save_path}")
    plt.close()
    
    return fig


def print_learning_summary(metrics):
    """Print a summary of learning progress."""
    print("\n" + "="*80)
    print("IQL TRAINING SUMMARY")
    print("="*80)
    
    if metrics['policy_loss']:
        print(f"\nPolicy Loss:")
        print(f"  Initial: {metrics['policy_loss'][0]:.4f}")
        print(f"  Final:   {metrics['policy_loss'][-1]:.4f}")
        print(f"  Change:  {metrics['policy_loss'][-1] - metrics['policy_loss'][0]:.4f}")
        improvement = ((metrics['policy_loss'][0] - metrics['policy_loss'][-1]) / metrics['policy_loss'][0]) * 100
        print(f"  Improvement: {improvement:.2f}%")
        
        if improvement > 0:
            print("  ✓ Policy is LEARNING (loss decreased)")
        else:
            print("  ✗ Policy may not be learning (loss increased)")
    
    if metrics['vf_loss']:
        print(f"\nValue Function Loss:")
        print(f"  Initial: {metrics['vf_loss'][0]:.4f}")
        print(f"  Final:   {metrics['vf_loss'][-1]:.4f}")
        print(f"  Change:  {metrics['vf_loss'][-1] - metrics['vf_loss'][0]:.4f}")
    
    if metrics['vf_explained_var']:
        print(f"\nValue Explained Variance:")
        print(f"  Initial: {metrics['vf_explained_var'][0]:.4f}")
        print(f"  Final:   {metrics['vf_explained_var'][-1]:.4f}")
        print(f"  (Closer to 1.0 is better)")
    
    if metrics['steps_trained']:
        print(f"\nTotal Training Steps: {int(metrics['steps_trained'][-1]):,}")
    
    print("="*80)


if __name__ == "__main__":
    import numpy as np
    
    # Parse logs
    print("Parsing training logs...")
    metrics = parse_training_log()
    
    # Print summary
    print_learning_summary(metrics)
    
    # Plot metrics
    if any(metrics.values()):
        print("\nGenerating training plots...")
        plot_training_metrics(metrics)
    else:
        print("No training metrics found in logs.")
