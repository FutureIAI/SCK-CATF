
import numpy as np
import torch
import torch.nn.functional as F
import time
import matplotlib.pyplot as plt
from datetime import datetime
import os
from tqdm import tqdm


def _windows_long_path(path):
    """Return an extended Windows path when the legacy MAX_PATH may apply."""
    absolute_path = os.path.abspath(path)
    if (
        os.name == 'nt'
        and len(absolute_path) >= 240
        and not absolute_path.startswith('\\\\?\\')
    ):
        return '\\\\?\\' + absolute_path
    return path


class ModelTrainer:
    def __init__(self, model, device, save_prefix='', save_dir='outputs/saved_models'):
        self.model = model.to(device)
        self.device = device
        self.save_prefix = save_prefix or model.get_model_name()
        self.save_dir = save_dir

        os.makedirs(_windows_long_path(save_dir), exist_ok=True)

        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.model_save_path = os.path.join(save_dir, f"{self.save_prefix}_{self.timestamp}")
        os.makedirs(_windows_long_path(self.model_save_path), exist_ok=True)

    def _primary_loss(self, prediction, labels, loss_function, group_ids=None):
        """Use a model-specific primary objective when explicitly provided."""
        if hasattr(self.model, 'compute_primary_loss'):
            return self.model.compute_primary_loss(
                prediction, labels, loss_function, group_ids=group_ids
            )
        return loss_function(prediction, labels)

    def _predict_and_loss(self, seq, labels, loss_function,
                          include_auxiliary=True, group_ids=None,
                          auxiliary_context=None):
        """Forward pass compatible with standard and auxiliary-loss models."""
        if (
            auxiliary_context is not None
            and hasattr(self.model, "set_auxiliary_context")
        ):
            self.model.set_auxiliary_context(auxiliary_context)
        if getattr(self.model, 'supports_auxiliary_loss', False):
            model_output = self.model(seq, return_aux=True)
            y_pred = model_output['prediction']
            loss = self._primary_loss(
                y_pred, labels, loss_function, group_ids=group_ids
            )
            if include_auxiliary:
                if getattr(self.model, 'supports_auxiliary_context', False):
                    loss = loss + self.model.compute_auxiliary_loss(
                        model_output, labels,
                        auxiliary_context=auxiliary_context,
                    )
                else:
                    loss = loss + self.model.compute_auxiliary_loss(
                        model_output, labels
                    )
            return y_pred, loss

        y_pred = self.model(seq)
        loss = self._primary_loss(
            y_pred, labels, loss_function, group_ids=group_ids
        )
        return y_pred, loss

    def _validation_metrics(self, loader, loss_function):
        """Return macro-bearing MSE and macro-bearing RMSE for one loader."""

        self.model.eval()
        if hasattr(self.model, "set_auxiliary_context"):
            self.model.set_auxiliary_context(None)
        batch_mses = []
        group_sums = {}
        group_counts = {}
        with torch.no_grad():
            for batch in loader:
                data, label = batch[:2]
                group_ids = batch[2] if len(batch) > 2 else None
                data, label = data.to(self.device), label.to(self.device)
                y_pred, _ = self._predict_and_loss(
                    data, label, loss_function, include_auxiliary=False
                )
                squared_error = (y_pred - label) ** 2
                if group_ids is None:
                    batch_mses.append(torch.mean(squared_error).item())
                else:
                    group_ids = group_ids.reshape(-1).cpu()
                    per_sample = squared_error.reshape(-1).cpu()
                    for group_id in torch.unique(group_ids).tolist():
                        mask = group_ids == group_id
                        group_sums[group_id] = (
                            group_sums.get(group_id, 0.0)
                            + float(per_sample[mask].sum())
                        )
                        group_counts[group_id] = (
                            group_counts.get(group_id, 0) + int(mask.sum())
                        )
        if group_sums:
            group_mse = [
                group_sums[group_id] / group_counts[group_id]
                for group_id in sorted(group_sums)
            ]
            mse = float(np.mean(group_mse))
            rmse = float(np.mean(np.sqrt(np.maximum(group_mse, 0.0))))
        else:
            mse = float(np.average(batch_mses))
            rmse = float(np.sqrt(max(mse, 0.0)))
        return mse, rmse

    def train(self, epochs, loss_function, optimizer, train_loader, test_loader,
              scheduler=None, saveModel=True, use_early_stopping=True,
              early_stopping_patience=20, selection_name='test',
              select_last_epoch=False, checkpoint_min_fraction=0.0):
        if not 0.0 <= float(checkpoint_min_fraction) < 1.0:
            raise ValueError("checkpoint_min_fraction must lie in [0, 1)")
        if select_last_epoch and use_early_stopping:
            raise ValueError(
                "select_last_epoch requires use_early_stopping=False"
            )
        selection_name = str(selection_name or 'test').strip().lower()
        selection_tag = ''.join(
            char if char.isalnum() else '_' for char in selection_name
        ).strip('_') or 'test'
        min_test_mse = float('inf')
        min_selection_metric = float('inf')
        selection_metric = str(
            getattr(self.model, 'checkpoint_selection_metric', 'mse')
        ).strip().lower()
        if selection_metric not in {'mse', 'macro_rmse'}:
            raise ValueError(
                "checkpoint_selection_metric must be 'mse' or 'macro_rmse'"
            )
        best_state_dict = None
        best_epoch = 0
        epochs_without_improvement = 0
        effective_patience = (
            epochs if getattr(self.model, 'requires_full_training_schedule', False)
            else early_stopping_patience
        )
        checkpoint_start_epoch = int(
            round(float(checkpoint_min_fraction) * max(epochs - 1, 0))
        )
        swa_window = int(getattr(self.model, 'checkpoint_swa_window', 0))
        if not 0 <= swa_window <= epochs:
            raise ValueError("checkpoint_swa_window must lie in [0, epochs]")
        swa_state = None
        swa_count = 0

        train_mse = []
        test_mse = []

        start_time = time.time()

        for epoch in range(epochs):
            if hasattr(self.model, 'set_training_progress'):
                progress = epoch / max(epochs - 1, 1)
                self.model.set_training_progress(progress)
            self.model.train()
            train_mse_loss = []
            for batch in train_loader:
                seq, labels = batch[:2]
                auxiliary_context = batch[2] if len(batch) > 2 else None
                seq, labels = seq.to(self.device), labels.to(self.device)
                if auxiliary_context is not None:
                    auxiliary_context = auxiliary_context.to(self.device)
                optimizer.zero_grad()
                _, loss = self._predict_and_loss(
                    seq, labels, loss_function,
                    auxiliary_context=auxiliary_context,
                )
                train_mse_loss.append(loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )
                optimizer.step()
            train_av_mseloss = np.average(train_mse_loss)
            train_mse.append(train_av_mseloss)

            test_av_mseloss, test_macro_rmse = self._validation_metrics(
                test_loader, loss_function
            )
            selection_value = (
                test_macro_rmse if selection_metric == 'macro_rmse'
                else test_av_mseloss
            )
            test_mse.append(test_av_mseloss)

            if scheduler:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(test_av_mseloss)
                else:
                    scheduler.step()

            if swa_window and epoch >= epochs - swa_window:
                current_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                if swa_state is None:
                    swa_state = current_state
                else:
                    for key in swa_state:
                        swa_state[key].add_(current_state[key])
                swa_count += 1

            checkpoint_eligible = epoch >= checkpoint_start_epoch
            is_new_best = (
                epoch == epochs - 1
                if select_last_epoch
                else (
                    checkpoint_eligible
                    and selection_value < min_selection_metric
                )
            )
            if is_new_best:
                min_test_mse = test_av_mseloss
                min_selection_metric = selection_value
                best_state_dict = {k: v.clone() for k, v in self.model.state_dict().items()}
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epoch % 5 == 0 or epoch == epochs - 1 or is_new_best:
                current_lr = optimizer.param_groups[0]['lr']
                marker = ' *' if is_new_best else ''
                metric_label = (
                    f'{selection_name}_macro_RMSE'
                    if selection_metric == 'macro_rmse'
                    else f'{selection_name}_MSE'
                )
                tqdm.write(f'Epoch {epoch}: LR = {current_lr:10.8f}, '
                           f'train_loss = {train_av_mseloss:10.8f}, '
                           f'{metric_label} = {selection_value:10.8f}'
                           f'{marker}')

            if (use_early_stopping
                    and epochs_without_improvement >= effective_patience):
                tqdm.write(f'Early stopping at epoch {epoch} '
                           f'(no improvement for {early_stopping_patience} epochs)')
                break

        checkpoint_strategy = 'best'
        if swa_count:
            averaged_state = {
                key: value / float(swa_count)
                for key, value in swa_state.items()
            }
            self.model.load_state_dict(averaged_state)
            min_test_mse, test_macro_rmse = self._validation_metrics(
                test_loader, loss_function
            )
            min_selection_metric = (
                test_macro_rmse if selection_metric == 'macro_rmse'
                else min_test_mse
            )
            best_state_dict = averaged_state
            best_epoch = len(train_mse) - swa_count + 1
            checkpoint_strategy = 'swa'
        elif best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)

        if saveModel:
            model_filename = (f'{self.save_prefix}_best_epoch{best_epoch}'
                              f'_{selection_tag}mse{min_test_mse:.6f}.pth')
            model_path = os.path.join(self.model_save_path, model_filename)

            checkpoint = {
                'model_state_dict': best_state_dict,
                'model_name': self.save_prefix,
                'best_epoch': best_epoch,
                'min_test_mse': min_test_mse,
                'selection_metric': selection_metric,
                'min_selection_metric': min_selection_metric,
                'selection_name': selection_name,
                'checkpoint_strategy': checkpoint_strategy,
                'swa_window': swa_window,
                'timestamp': self.timestamp,
                'total_epochs': len(train_mse),
                'model_config': self.model.configs.__dict__ if hasattr(self.model, 'configs') else None
            }
            # A file object avoids PyTorch's ASCII path probe.  The extended
            # path prefix also allows Unicode project roots whose full model
            # artifact path exceeds the legacy Windows 260-character limit.
            with open(_windows_long_path(model_path), 'wb') as checkpoint_file:
                torch.save(checkpoint, checkpoint_file)

            print(f'\nModel saved to: {model_path}')
            print(f'Duration: {time.time() - start_time:.0f} seconds')

            self._plot_training_curve(
                len(train_mse), train_mse, test_mse, best_epoch,
                selection_name=selection_name,
            )
            print(
                f'Best epoch: {best_epoch}, '
                f'min_{selection_name}_MSE: {min_test_mse:.8f}'
            )

            history_path = os.path.join(self.model_save_path,
                                        f'{self.save_prefix}_training_history.npy')
            with open(_windows_long_path(history_path), 'wb') as history_file:
                np.save(history_file, {
                    'train_mse': train_mse,
                    'test_mse': test_mse,
                    'best_epoch': best_epoch,
                    'min_test_mse': min_test_mse,
                    'selection_name': selection_name,
                    'checkpoint_strategy': checkpoint_strategy,
                    'swa_window': swa_window,
                })
        else:
            model_path = ''

        return self.model, min_test_mse, model_path

    def _plot_training_curve(self, epochs, train_mse, test_mse, best_epoch=None,
                             selection_name='test'):
        plt.figure(figsize=(10, 6))
        plt.plot(range(epochs), train_mse, color='b', label='train_MSE', linewidth=2)
        plt.plot(
            range(epochs), test_mse, color='r',
            label=f'{selection_name}_MSE', linewidth=2,
        )
        if best_epoch is not None:
            plt.axvline(x=best_epoch - 1, color='g', linestyle='--',
                        label=f'Best epoch ({best_epoch})', alpha=0.7)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('MSE Loss', fontsize=12)
        plt.title(
            f'{self.save_prefix.upper()} Training and {selection_name.title()} Loss',
            fontsize=14,
        )
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plot_path = os.path.join(self.model_save_path,
                                 f'{self.save_prefix}_training_loss_curve.png')
        with open(_windows_long_path(plot_path), 'wb') as plot_file:
            plt.savefig(plot_file, format='png', dpi=300, bbox_inches='tight')
        plt.close()
