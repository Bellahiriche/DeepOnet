import torch #  pour créer et entraîner des réseaux de neurones
import torch.nn as nn # Outils pour réseaux de neurones
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import time

# GPU ou CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Entraînement sur : {device}")


class DeepONet(nn.Module):
    def __init__(self, n_sensors, p_embed):
        super(DeepONet, self).__init__()
        
        # Branch Net : Traite la fonction d'entrée u0
        self.branch_net = nn.Sequential( # enchaîner plusieurs couches Chaque sortie de couche devient l’entrée de la suivante
            nn.Linear(n_sensors, 128), # couche dense qui prend n_sensors et produit 128 sortie, chaque sortie est combinaison linéaire des entrée
            nn.Tanh(), # fontion d'activation transforme les sorties de la couche linéaire pour introduire de la non-linéarité: ses valeurs entre -1 et 1
            nn.Linear(128, 128), # Couche ajoutée pour plus de profondeur
            nn.Tanh(),
            nn.Linear(128, 128), # Couche ajoutée pour plus de profondeur
            nn.Tanh(),
            nn.Linear(128, p_embed) #Produit un vecteur de taille p_embed, Cet embedding sera ensuite combiné avec la sortie du réseau trunc
        )
        
        # Trunk Net : Traite les coordonnées (x, t)
        self.trunk_net = nn.Sequential(
            nn.Linear(2, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128), 
            nn.Tanh(),
            nn.Linear(128, p_embed)
        )
        #rend la convergence plus rapide et plus stable, en particulier lorsque la solution analytique n'est pas centrée en zéro
        self.bias = nn.Parameter(torch.zeros(1))
        # Initialisation des poids pour donner de bonnes valeurs de départ aux paramètres internes du réseau (les poids  et les biais ) avant que l'entraînement ne commence
        self.apply(self._init_weights) #exécute la fonction sur chacun nn.linear, nnsequential et nn.tanh

    def _init_weights(self, m): # Fonction pour initialiser les couches linéaires
        if isinstance(m, nn.Linear): # Vérifie si m est une couche linéaire
            nn.init.xavier_normal_(m.weight) # Initialisation Xavier (meilleure pour les réseaux profonds)
            if m.bias is not None: # Si la couche possède un biais
                nn.init.zeros_(m.bias) # On met les biais à zéro

    def forward(self, u_input, z_input):
        # u_input: (batch, n_sensors)
        # z_input: (batch, 2)
        
        b = self.branch_net(u_input)  # (batch, p)
        t = self.trunk_net(z_input)   # (batch, p)
        
        u_pred = torch.sum(b * t, dim=1, keepdim=True) + self.bias
        return u_pred

# Solution analytique

def analytical_solution(x, t, A, k, alpha, L):
    return A * np.exp(-alpha * (k * np.pi / L)**2 * t) * np.sin(k * np.pi * x / L)  

# Génération des donnée

L = 1.0 #longueur de la barre
T = 0.5 # Durée totale simulée
alpha = 0.01 #diffusivité thermique du matériau
N_sensors = 50 # Nombre de capteurs pour u0(x)
N_functions = 1000  # Nombre de solutions différentes générées
N_points_per_func = 100 # Nombre de points (x,t) interrogés par fonction
P_embed = 100 # Taille de l'embedding branch et trunk

sensor_points = np.linspace(0, L, N_sensors, dtype=np.float32) #créer un vecteur de points espacées entre 0 et L

def generate_data():
    U_branch_list = []
    Z_trunk_list = []
    Y_true_list = []
    
    print("Génération des données en cours...")
    for _ in range(N_functions):
        A = np.random.uniform(0.1, 3.5) #génère un nombre réel aléatoire compris entre 0.1 et 3.5 selon une distribution uniforme
        k = np.random.randint(1, 6)  #génère un entier aléatoire entre 1 inclus et 6   
        
        u0_i = analytical_solution(sensor_points, 0.0, A, k, alpha, L) # solution a t=0
        
        X_query = np.random.uniform(0, L, N_points_per_func) # génère 100 points uniformément entre 0 et L
        T_query = np.random.uniform(0, T, N_points_per_func) # génère 100 points uniformément entre 0 et T
        Z_trunk_i = np.vstack([X_query, T_query]).T #empile verticalement les deux tableau puis faire transposée
        
        Y_true_i = analytical_solution(X_query, T_query, A, k, alpha, L) #solution analytique
        
        U_branch_i = np.tile(u0_i, (N_points_per_func, 1)) #réplique u0i 100 fois en ligne et une fois en colone

        U_branch_list.append(U_branch_i)
        Z_trunk_list.append(Z_trunk_i)
        Y_true_list.append(Y_true_i[:, None]) # ajouter en transformant en matrice colone
    # convertir les tableaux numpy en tensor pytorch compatible avec les résaux neurones

    U_branch = torch.from_numpy(np.vstack(U_branch_list)).float()
    Z_trunk = torch.from_numpy(np.vstack(Z_trunk_list)).float()
    Y_true = torch.from_numpy(np.vstack(Y_true_list)).float()
    
    return U_branch, Z_trunk, Y_true

U_branch, Z_trunk, Y_true = generate_data()

# Transfert des données sur GPU si dispo
dataset = TensorDataset(U_branch.to(device), Z_trunk.to(device), Y_true.to(device))
dataloader = DataLoader(dataset, batch_size=512, shuffle=True) # Batch size augmenté

# Entrainement

epochs = 1000 # Nombre total d'époques Augmenté pour permettre la convergence
learning_rate = 1e-3 # Taux d'apprentissage

model = DeepONet(N_sensors, P_embed).to(device)
criterion = nn.MSELoss() #fonction de perte mesure l’écart moyen entre les valeurs prédites par le modèle et les valeurs vraies
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) # optimiseur utilisé à chaque étape d’entraînement pour modifier les poids et biais afin de réduire la perte.

# SCHEDULER: Réduit le Learning Rate sur 2 si la perte n'a pas diminué
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50)

print(f"\nDébut de l'entraînement ({epochs} époques)...")
start_time = time.time() # Début du chronomètre
loss_history = [] # Stockage des pertes
#  Boucle d'entraînement
for epoch in range(epochs):
    model.train() # Active le mode entraînement
    total_loss = 0 # Perte totale de l'époque
    
    for u_batch, z_batch, y_batch in dataloader: # Pour chaque mini-batch
        optimizer.zero_grad() # Réinitialise les gradients
        y_pred = model(u_batch, z_batch) # Prédiction réseau
        loss = criterion(y_pred, y_batch) # Calcule la perte
        loss.backward() # Rétropropagation
        optimizer.step() # Mise à jour des paramètres
        total_loss += loss.item() * u_batch.size(0) # Accumule la perte pondérée

    avg_loss = total_loss / len(dataset) # Moyenne sur tout le dataset
    loss_history.append(avg_loss)
    
    # Mise à jour du learning rate
    scheduler.step(avg_loss) # Peut réduire le learning rate
    
    if (epoch + 1) % 100 == 0: # Affiche tous les 100 epochs
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.6e} | LR: {current_lr:.2e}')

print(f"Fin. Temps: {time.time() - start_time:.2f}s") # Temps total

# Visualisation

model.eval() # Mode évaluation (pas de gradients)

# Paramètres de test 
A_test, k_test = 3.0, 5 
x_test = np.linspace(0, L, 100) # Grille spatiale
t_test = np.linspace(0, T, 100) # Grille temporelle
X_test, T_test = np.meshgrid(x_test, t_test) # Grille 2D (100×100)

u0_test = analytical_solution(sensor_points, 0.0, A_test, k_test, alpha, L)
U_branch_test = torch.from_numpy(np.tile(u0_test, (len(X_test.flatten()), 1))).float().to(device)
Z_trunk_test = torch.from_numpy(np.vstack([X_test.flatten(), T_test.flatten()]).T).float().to(device)

with torch.no_grad(): # Pas de calcul de gradient
    y_pred_flat = model(U_branch_test, Z_trunk_test).cpu().numpy() # Prédiction

u_pred_grid = y_pred_flat.reshape(len(t_test), len(x_test)) # Reshape en grille
u_true_grid = analytical_solution(X_test, T_test, A_test, k_test, alpha, L)

l2_error = np.linalg.norm(u_pred_grid - u_true_grid) / np.linalg.norm(u_true_grid) # Erreur relative

# VISUALISATION 
plt.figure(figsize=(14, 5))

# Graphique 1: Vraie Solution
plt.subplot(1, 3, 1)
plt.title(f"Analytique (A={A_test}, k={k_test})")
plt.imshow(u_true_grid, aspect='auto', extent=[0, L, T, 0], cmap='viridis', interpolation='bicubic')
plt.colorbar()

# Graphique 2: Prédiction
plt.subplot(1, 3, 2)
plt.title(f"DeepONet (Erreur L2: {l2_error:.4f})")
plt.imshow(u_pred_grid, aspect='auto', extent=[0, L, T, 0], cmap='viridis', interpolation='bicubic')
plt.colorbar()

# Graphique 3: Erreur Absolue (Pour voir où le modèle se trompe)
plt.subplot(1, 3, 3)
plt.title("Erreur Absolue |True - Pred|")
error_map = np.abs(u_true_grid - u_pred_grid)
plt.imshow(error_map, aspect='auto', extent=[0, L, T, 0], cmap='inferno', interpolation='bicubic')
plt.colorbar()

plt.tight_layout()
plt.show()
