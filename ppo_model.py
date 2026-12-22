
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer, std=2**0.5, bias_const=0.0):
    """
    Orthogonal initialization.
    PPO에서 자주 사용하는 신경망 초기화 방식.
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """
    Parameter Sharing PPO용 Actor-Critic 네트워크.

    모든 로봇이 동일한 네트워크를 공유한다.

    Input:
        obs: (batch_size, obs_dim)

    Output:
        logits: (batch_size, action_dim)
        value:  (batch_size,)
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        # Actor와 Critic이 공유하는 특징 추출부
        self.feature_network = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),

            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )

        # Actor: 행동별 logit 출력
        self.actor_head = layer_init(
            nn.Linear(hidden_dim, action_dim),
            std=0.01,
        )

        # Critic: 상태 가치 출력
        self.critic_head = layer_init(
            nn.Linear(hidden_dim, 1),
            std=1.0,
        )

    def forward(self, obs):
        features = self.feature_network(obs)

        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)

        return logits, value

    def get_action_and_value(self, obs, action=None):
        """
        행동 선택 및 PPO 학습에 필요한 값 계산.

        Returns:
            action
            log_probability
            entropy
            value
        """

        logits, value = self.forward(obs)

        distribution = Categorical(logits=logits)

        if action is None:
            action = distribution.sample()

        log_probability = distribution.log_prob(action)
        entropy = distribution.entropy()

        return action, log_probability, entropy, value
