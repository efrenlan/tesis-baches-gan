import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.utils as vutils
from torch.utils.tensorboard import SummaryWriter
import weave
from PIL import Image
import numpy as np

# Importamos las arquitecturas
from models import Generator, Discriminator, PerceptualLoss

def train():
    # 1. Inicializar Weave (Creará un proyecto de rastreo automático en la nube)
    weave.init("tesis-baches-weave")

    # CONFIGURACIÓN DE HIPERPARÁMETROS
    lr_G = 0.0002
    lr_D = 0.0001
    batch_size = 16
    epochs = 800
    z_dim = 100
    features_g = 64
    features_d = 64
    lambda_perceptual = 0.01
    image_size = 64

    # Inicializar el escritor de TensorBoard 
    writer = SummaryWriter(log_dir="runs/LSGAN_Perceptual_64x64")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Entrenando en el dispositivo: {device}")

    # PREPARACIÓN DEL DATASET
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) 
    ])

    dataset_path = os.path.join("data", "baches")
    if not os.path.exists(dataset_path):
        print(f"[!] Error: No se encontró la carpeta de datos en {dataset_path}")
        return

    dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    # INICIALIZACIÓN DE MODELOS Y OPTIMIZADORES
    netG = Generator(z_dim=z_dim, features_g=features_g).to(device)
    netD = Discriminator(features_d=features_d).to(device)
    perceptual_criterion = PerceptualLoss().to(device)
    lsgan_criterion = nn.MSELoss()

    optimizerG = optim.Adam(netG.parameters(), lr=lr_G, betas=(0.5, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=lr_D, betas=(0.5, 0.999))

    fixed_noise = torch.randn(16, z_dim, 1, 1, device=device)

    # 2. Crear una lista para almacenar los registros que irán a la tabla de Weave
    evaluacion_baches = []

    print("[*] Inicio del bucle de entrenamiento...")
    
    # Variable para contar los pasos globales
    global_step = 0
    
    # BUCLE PRINCIPAL DE ENTRENAMIENTO
    for epoch in range(epochs):
        for batch_idx, (real_images, _) in enumerate(dataloader):
            real_images = real_images.to(device)
            current_batch_size = real_images.size(0)

            # OPTIMIZAR DISCRIMINADOR (D)
            netD.zero_grad()
            pred_real = netD(real_images).view(-1)
            loss_D_real = lsgan_criterion(pred_real, torch.ones_like(pred_real))

            noise = torch.randn(current_batch_size, z_dim, 1, 1, device=device)
            fake_images = netG(noise)
            pred_fake = netD(fake_images.detach()).view(-1)
            loss_D_fake = lsgan_criterion(pred_fake, torch.zeros_like(pred_fake))

            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward()
            optimizerD.step()

            # OPTIMIZAR GENERADOR (G)
            netG.zero_grad()
            pred_fake_G = netD(fake_images).view(-1)
            loss_G_adversarial = lsgan_criterion(pred_fake_G, torch.ones_like(pred_fake_G))
            loss_G_perceptual = perceptual_criterion(real_images, fake_images)

            loss_G_total = loss_G_adversarial + (lambda_perceptual * loss_G_perceptual)
            loss_G_total.backward()
            optimizerG.step()
            
            global_step += 1

        # MONITOREO Y REGISTRO EN TENSORBOARD POR ÉPOCA
        print(f"Época [{epoch+1}/{epochs}] | Loss D: {loss_D.item():.4f} | Loss G Total: {loss_G_total.item():.4f}")
        
        # Guardar pérdidas escalares en TensorBoard
        writer.add_scalar("Loss/Discriminator", loss_D.item(), epoch + 1)
        writer.add_scalar("Loss/Generator_Adversarial", loss_G_adversarial.item(), epoch + 1)
        writer.add_scalar("Loss/Generator_Perceptual", loss_G_perceptual.item(), epoch + 1)
        writer.add_scalar("Loss/Generator_Total", loss_G_total.item(), epoch + 1)

        # Cada 5 épocas, guardar una cuadrícula de imágenes para verlas en la pestaña 'Images' de TensorBoard
        if (epoch + 1) % 5 == 0:
            with torch.no_grad():
                fake_samples = netG(fixed_noise).detach().cpu()
                grid = vutils.make_grid(fake_samples, nrow=4, normalize=True)
                
                # Enviar la cuadrícula de baches a TensorBoard
                writer.add_image("Baches_Generados", grid, epoch + 1)

        # CONTROL DE CALIDAD CON WEAVE (Cada 10 épocas)
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                # Generamos baches con el ruido fijo
                fake_samples = netG(fixed_noise).detach().cpu()
                
                # Tomamos el primer bache real y el primer bache falso del lote actual para comparar
                # Desnormalizamos de [-1, 1] a [0, 255]
                real_img_np = ((real_images[0].detach().cpu().numpy().transpose(1, 2, 0) + 1) / 2.0 * 255).astype(np.uint8)
                fake_img_np = ((fake_samples[0].numpy().transpose(1, 2, 0) + 1) / 2.0 * 255).astype(np.uint8)
                
                # Convertimos a formato PIL para que Weave lo procese como imagen nativa
                pil_real = Image.fromarray(real_img_np)
                pil_fake = Image.fromarray(fake_img_np)

                # Guardamos los datos en nuestra lista estructurada
                evaluacion_baches.append({
                    "Epoca": epoch + 1,
                    "Bache Real Target": pil_real,
                    "Bache Sintetizado GAN": pil_fake,
                    "Loss_Adversarial": loss_G_adversarial.item(),
                    "Loss_Perceptual": loss_G_perceptual.item()
                })

    # Publicar la tabla de evaluación en el panel de Weave al finalizar
    print("[*] Publicando tabla de evolución en Weave...")
    weave.publish(evaluacion_baches, name="tabla_evolucion_baches")

    # Cerrar el escritor de TensorBoard de forma limpia
    writer.close()

    # Guardar los pesos finales localmente
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(netG.state_dict(), "checkpoints/generator_64.pth")
    print("[*] Entrenamiento y publicación en Weave listos. Pesos guardados.")

if __name__ == "__main__":
    train()