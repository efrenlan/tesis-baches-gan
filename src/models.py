import torch
import torch.nn as nn
import torchvision.models as models


# ARQUITECTURA DEL GENERADOR (G) - DISEÑO CONVOLUCIONAL PURO
class Generator(nn.Module):
    def __init__(self, z_dim=100, channels_img=3, features_g=64):
        """
        Generador para baches sintéticos de 64x64.
        Aumenta progresivamente la resolución usando Convoluciones Traspuestas.
        """
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            # Entrada: Vector z de tamaño (z_dim x 1 x 1)
            nn.ConvTranspose2d(z_dim, features_g * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(features_g * 8),
            nn.ReLU(True),
            # Estado actual: (features_g * 8) x 4 x 4
            
            nn.ConvTranspose2d(features_g * 8, features_g * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_g * 4),
            nn.ReLU(True),
            # Estado actual: (features_g * 4) x 8 x 8
            
            nn.ConvTranspose2d(features_g * 4, features_g * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_g * 2),
            nn.ReLU(True),
            # Estado actual: (features_g * 2) x 16 x 16
            
            nn.ConvTranspose2d(features_g * 2, features_g, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_g),
            nn.ReLU(True),
            # Estado actual: (features_g) x 32 x 32
            
            nn.ConvTranspose2d(features_g, channels_img, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh() 
            # Salida final: (channels_img) x 64 x 64 escalada en el rango [-1, 1]
        )

    def forward(self, x):
        return self.net(x)


# 2. ARQUITECTURA DEL DISCRIMINADOR (D) - OPTIMIZADO PARA LSGAN
class Discriminator(nn.Module):
    def __init__(self, channels_img=3, features_d=64):
        """
        Discriminador/Crítico para evaluar baches de 64x64.
        REGLA DE LSGAN: No utiliza activación Sigmoid en la última capa;
        devuelve un valor lineal crudo para el cálculo de mínimos cuadrados (MSE).
        """
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            # Entrada: Imagen de 3 x 64 x 64
            nn.Conv2d(channels_img, features_d, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # Estado actual: (features_d) x 32 x 32
            
            nn.Conv2d(features_d, features_d * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_d * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # Estado actual: (features_d * 2) x 16 x 16
            
            nn.Conv2d(features_d * 2, features_d * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_d * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # Estado actual: (features_d * 4) x 8 x 8
            
            nn.Conv2d(features_d * 4, features_d * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_d * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # Estado actual: (features_d * 8) x 4 x 4
            
            nn.Conv2d(features_d * 8, 1, kernel_size=4, stride=1, padding=0)
            # Salida final: Un mapa de características escalar crudo (sin Sigmoid)
        )

    def forward(self, x):
        return self.net(x)


# 3. PÉRDIDA PERCEPTUAL (EXTRACTOR DE CARACTERÍSTICAS VGG-16)
class PerceptualLoss(nn.Module):
    def __init__(self):
        """
        Módulo extractor que calcula la distancia semántica/estilo entre 
        un bache real y uno falso usando las capas internas de VGG-16.
        """
        super(PerceptualLoss, self).__init__()
        # Cargamos los pesos preentrenados de VGG-16 de forma nativa
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        
        # Extraemos las primeras capas (por ejemplo, hasta conv3_3, bloque índice 16)
        self.slice = nn.Sequential(*list(vgg.children())[:16])
        
        # CONGELAR GRADIENTES: Técnica de Transfer Learning Pasivo
        for param in self.slice.parameters():
            param.requires_grad = False
            
        self.mse = nn.MSELoss()

    def forward(self, real_img, fake_img):
        """
        Calcula la pérdida perceptual comparando las activaciones de las redes.
        Dado que VGG espera un rango aproximado de [0, 1] o normalizado por ImageNet,
        y nuestra GAN produce [-1, 1] por la Tanh, re-escalamos internamente los tensores.
        """
        real_scaled = (real_img + 1) / 2.0
        fake_scaled = (fake_img + 1) / 2.0
        
        # Extraer mapas de características
        features_real = self.slice(real_scaled)
        features_fake = self.slice(fake_scaled)
        
        # Retornar el Error Cuadrático Medio entre ambas representaciones astratctas
        return self.mse(features_real, features_fake)