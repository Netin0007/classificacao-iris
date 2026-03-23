import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Preparação dos Dados e Ambiente
def carregar_e_preparar_dados():
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Discretização dos estados (transformando valores contínuos em categorias para a Q-Table)
    discretizer = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='uniform')
    X_discrete = discretizer.fit_transform(X).astype(int)
    
    return train_test_split(X_discrete, y, test_size=0.3, random_state=None)

# 2. Definição do Agente Q-Learning
class QLearningAgent:
    def __init__(self, n_actions=3, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {} # Dicionário para lidar com estados dinâmicos

    def get_state_key(self, state):
        return tuple(state)

    def choose_action(self, state):
        state_key = self.get_state_key(state)
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.n_actions)
            
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.n_actions) # Explorar
        else:
            return np.argmax(self.q_table[state_key]) # Explotar

    def learn(self, state, action, reward, next_state=None):
        state_key = self.get_state_key(state)
        
        # Como a classificação de uma amostra encerra o episódio, max Q(s', a') é 0
        max_next_q = 0 
        
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.n_actions)
            
        # Equação de Bellman
        self.q_table[state_key][action] = self.q_table[state_key][action] + \
            self.alpha * (reward + self.gamma * max_next_q - self.q_table[state_key][action])

# 3. Treinamento e Teste
def executar_experimento(episodios=1000):
    X_train, X_test, y_train, y_test = carregar_e_preparar_dados()
    agent = QLearningAgent()
    
    recompensas_por_episodio = []
    
    # Treinamento
    for ep in range(episodios):
        recompensa_total = 0
        for i in range(len(X_train)):
            estado = X_train[i]
            acao_correta = y_train[i]
            
            acao_escolhida = agent.choose_action(estado)
            recompensa = 1 if acao_escolhida == acao_correta else -1
            
            agent.learn(estado, acao_escolhida, recompensa)
            recompensa_total += recompensa
            
        recompensas_por_episodio.append(recompensa_total / len(X_train))

    # Teste
    y_pred = []
    for estado in X_test:
        acao = agent.choose_action(estado)
        y_pred.append(acao)
        
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    return acc, cm, recompensas_por_episodio

# 4. Repetições Experimentais (30 rodadas)
if __name__ == "__main__":
    rodadas = 30
    acuracias = []
    matrizes = []
    curvas_aprendizado = []
    
    print(f"Executando {rodadas} rodadas independentes...")
    for r in range(rodadas):
        acc, cm, curva = executar_experimento(episodios=100) # Ajuste episódios conforme necessário
        acuracias.append(acc)
        matrizes.append(cm)
        curvas_aprendizado.append(curva)
        
    acc_media = np.mean(acuracias)
    acc_std = np.std(acuracias)
    cm_media = np.mean(matrizes, axis=0)
    curva_media = np.mean(curvas_aprendizado, axis=0)
    
    print(f"Acurácia Média: {acc_media:.4f}")
    print(f"Desvio Padrão: {acc_std:.4f}")
    
    # 5. Gerar Gráficos (graficos.png)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Gráfico 1: Curva de Aprendizado
    axes[0].plot(curva_media)
    axes[0].set_title('Curva de Aprendizado Média')
    axes[0].set_xlabel('Episódios')
    axes[0].set_ylabel('Recompensa Média')
    
    # Gráfico 2: Matriz de Confusão
    sns.heatmap(cm_media, annot=True, fmt=".1f", cmap="Blues", ax=axes[1],
                xticklabels=['Setosa', 'Versicolor', 'Virginica'],
                yticklabels=['Setosa', 'Versicolor', 'Virginica'])
    axes[1].set_title('Matriz de Confusão Média')
    axes[1].set_xlabel('Predito')
    axes[1].set_ylabel('Real')
    
    plt.tight_layout()
    plt.savefig('graficos.png')
    plt.show()