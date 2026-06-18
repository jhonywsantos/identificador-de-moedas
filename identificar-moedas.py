import os
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
from datetime import datetime

# ============================================================
# CONFIGURAÇÕES
# ============================================================

DATASET_PATH = "moedas_imagens"
OUTPUT_PATH = "resultados_classificacao"  # Pasta onde serão salvos os resultados

# Mapeamento das imagens de referência com suas classificações
REFERENCE_CLASSIFICATIONS = {
    "01.png": "5 centavos",
    "02.png": "25 centavos",
    "03.png": "50 centavos",
    "04.png": "25 centavos",
    "05.png": "50 centavos",
    "06.png": "1 real",
    "07.png": "10 centavos",
    "08.png": "50 centavos",
    "09.png": "10 centavos",
    "10.png": "1 real",
    "11.png": "5 centavos",
    "12.png": "1 real",
    "13.png": "não-moeda",
    "14.png": "não-moeda",
    "15.png": "não-moeda",
    "16.png": "não-moeda",
    "17.png": "não-moeda",
    "18.png": "não-moeda",
    "19.png": "não-moeda",
    "20.png": "não-moeda",
    "21.png": "não-moeda",
    "22.png": "não-moeda",
    "23.png": "não-moeda",
    "24.png": "não-moeda",
    "25.png": "50 centavos",
    "26.png": "1 real",
    "27.png": "25 centavos",
    "28.png": "1 real",
    "29.png": "50 centavos",
    "30.png": "5 centavos",
    "31.png": "1 real",
    "32.png": "10 centavos",
    "33.png": "5 centavos",
    "34.png": "50 centavos",
    "35.png": "10 centavos",
    "36.png": "1 real",
    "37.png": "não-moeda",
    "38.png": "não-moeda",
    "39.png": "não-moeda",
    "40.png": "não-moeda",
    "41.png": "não-moeda",
    "42.png": "não-moeda",
    "43.png": "não-moeda",
    "44.png": "não-moeda",
    "45.png": "não-moeda",
    "46.png": "não-moeda",
    "47.png": "não-moeda",
    "48.png": "não-moeda",
    "49.png": "não-moeda",
    "50.png": "não-moeda",
    "51.png": "não-moeda",
    "52.png": "não-moeda",
    "53.png": "5 centavos",
}

LBP_RADIUS = 1
LBP_POINTS = 8 * LBP_RADIUS

# ============================================================
# CRIAÇÃO DA PASTA DE SAÍDA
# ============================================================

def criar_pasta_saida():
    """Cria a pasta de saída"""
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
    
    print(f"✓ Pasta de resultados criada: {OUTPUT_PATH}")
    return OUTPUT_PATH

# ============================================================
# PRÉ-PROCESSAMENTO
# ============================================================

def preprocessar_imagem(img):
    """Pré-processa a imagem: converte para cinza e binariza"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return gray, thresh

def extrair_maior_contorno(thresh):
    """Extrai o maior contorno da imagem binarizada"""
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contornos) == 0:
        return None
    
    maior = max(contornos, key=cv2.contourArea)
    return maior

def extrair_lbp(gray):
    """Extrai o histograma LBP da imagem"""
    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, LBP_POINTS + 3), range=(0, LBP_POINTS + 2))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)
    return hist

def extrair_features_imagem(img):
    """Extrai features da imagem (área e LBP)"""
    gray, thresh = preprocessar_imagem(img)
    contorno = extrair_maior_contorno(thresh)
    
    if contorno is None:
        return None, gray, thresh, None
    
    area = cv2.contourArea(contorno)
    
    if area < 100:
        return None, gray, thresh, contorno
    
    lbp_features = extrair_lbp(gray)
    features = [area] + lbp_features.tolist()
    
    return features, gray, thresh, contorno

# ============================================================
# SALVAR IMAGEM COMBINADA
# ============================================================

def salvar_imagem_combinada(nome_arquivo, img_original, gray, thresh, contorno, classificacao, confianca, area):
    """Cria e salva uma única imagem com todas as informações combinadas"""
    
    # Remove extensão do arquivo
    nome_base = os.path.splitext(nome_arquivo)[0]
    
    # Definir o texto da classificação e cor
    if classificacao == "não-moeda":
        texto_classificacao = f"RESULTADO: NAO E UMA MOEDA"
        cor_texto = (0, 0, 255)  # Vermelho
        cor_fundo = (0, 0, 100)  # Azul escuro para fundo
    else:
        texto_classificacao = f"RESULTADO: MOEDA DE {classificacao.upper()}"
        cor_texto = (0, 255, 0)  # Verde
        cor_fundo = (0, 50, 0)  # Verde escuro para fundo
    
    # Preparar todas as imagens para terem o mesmo tamanho
    altura_original, largura_original = img_original.shape[:2]
    
    # Redimensionar para um tamanho padrão para a composição
    tamanho_composicao = (400, 400)
    
    # 1. Imagem original
    original_resized = cv2.resize(img_original, tamanho_composicao)
    
    # 2. Imagem em escala de cinza (converter para BGR para combinar)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    gray_resized = cv2.resize(gray_bgr, tamanho_composicao)
    
    # 3. Imagem binarizada (converter para BGR)
    thresh_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    thresh_resized = cv2.resize(thresh_bgr, tamanho_composicao)
    
    # 4. Imagem com contorno
    img_contorno = img_original.copy()
    if contorno is not None:
        # Ajustar o contorno para o tamanho redimensionado
        escala_x = tamanho_composicao[0] / largura_original
        escala_y = tamanho_composicao[1] / altura_original
        contorno_redimensionado = (contorno * np.array([escala_x, escala_y])).astype(np.int32)
        
        img_contorno_resized = cv2.resize(img_contorno, tamanho_composicao)
        cv2.drawContours(img_contorno_resized, [contorno_redimensionado], -1, (0, 255, 0), 3)
        
        # Desenhar círculo ao redor
        (x, y), raio = cv2.minEnclosingCircle(contorno_redimensionado)
        centro = (int(x), int(y))
        raio = int(raio)
        cv2.circle(img_contorno_resized, centro, raio, (255, 0, 0), 2)
    else:
        img_contorno_resized = cv2.resize(img_contorno, tamanho_composicao)
    
    # Adicionar títulos em cada imagem
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    
    # Título para cada imagem
    cv2.putText(original_resized, "ORIGINAL", (10, 30), font, font_scale, (255, 255, 255), thickness)
    cv2.putText(gray_resized, "ESCALA DE CINZA", (10, 30), font, font_scale, (255, 255, 255), thickness)
    cv2.putText(thresh_resized, "BINARIZADA (OTSU)", (10, 30), font, font_scale, (255, 255, 255), thickness)
    cv2.putText(img_contorno_resized, "CONTORNO DETECTADO", (10, 30), font, font_scale, (0, 255, 0), thickness)
    
    # Criar a imagem combinada (2x2 grid)
    linha_superior = np.hstack([original_resized, gray_resized])
    linha_inferior = np.hstack([thresh_resized, img_contorno_resized])
    
    # Combinar linhas
    grid_imagens = np.vstack([linha_superior, linha_inferior])
    
    # Adicionar painel de informações abaixo do grid
    altura_info = 150
    largura_total = grid_imagens.shape[1]
    
    # Criar painel de informações
    painel_info = np.zeros((altura_info, largura_total, 3), dtype=np.uint8)
    painel_info[:] = (40, 40, 40)  # Fundo cinza escuro
    
    # Adicionar informações no painel
    y_inicial = 35
    espacamento = 35
    
    # Título do resultado
    cv2.putText(painel_info, texto_classificacao, (20, y_inicial), 
                font, 1.0, cor_texto, 2)
    
    # Informações adicionais
    cv2.putText(painel_info, f"CONFIANCA: {confianca:.4f} ({confianca*100:.2f}%)", 
                (20, y_inicial + espacamento), font, 0.7, (255, 255, 255), 2)
    
    cv2.putText(painel_info, f"AREA DO OBJETO: {area:.0f} pixels", 
                (20, y_inicial + espacamento*2), font, 0.7, (255, 255, 255), 2)
    
    cv2.putText(painel_info, f"IMAGEM: {nome_arquivo}", 
                (20, y_inicial + espacamento*3), font, 0.7, (200, 200, 200), 1)
    
    # Adicionar uma barra colorida no topo do painel baseada no resultado
    if classificacao == "não-moeda":
        cv2.rectangle(painel_info, (0, 0), (largura_total, 5), (0, 0, 255), -1)
    else:
        cv2.rectangle(painel_info, (0, 0), (largura_total, 5), (0, 255, 0), -1)
    
    # Combinar grid com painel de informações
    imagem_final = np.vstack([grid_imagens, painel_info])
    
    # Salvar a imagem combinada
    nome_saida = os.path.join(OUTPUT_PATH, f"{nome_base}_RESULTADO_COMPLETO.png")
    cv2.imwrite(nome_saida, imagem_final)
    
    # Imprimir confirmação
    print(f"  ✓ Imagem combinada salva: {nome_saida}")
    
    return True

# ============================================================
# CARREGAR IMAGENS DE REFERÊNCIA
# ============================================================

def carregar_imagens_referencia():
    """Carrega todas as imagens de referência e suas features"""
    referencia_features = []
    referencia_labels = []
    referencia_nomes = []
    
    print("Carregando imagens de referência...")
    
    for nome_arquivo, classificacao in REFERENCE_CLASSIFICATIONS.items():
        caminho = os.path.join(DATASET_PATH, nome_arquivo)
        
        if not os.path.exists(caminho):
            print(f"  Aviso: {nome_arquivo} não encontrado")
            continue
        
        img = cv2.imread(caminho)
        if img is None:
            print(f"  Erro ao carregar {nome_arquivo}")
            continue
        
        features, _, _, _ = extrair_features_imagem(img)
        
        if features is not None:
            referencia_features.append(features)
            referencia_labels.append(classificacao)
            referencia_nomes.append(nome_arquivo)
    
    print(f"\n✓ Carregadas {len(referencia_features)} imagens de referência com sucesso!\n")
    return referencia_features, referencia_labels, referencia_nomes

# ============================================================
# COMPARAÇÃO E CLASSIFICAÇÃO
# ============================================================

def comparar_com_referencias(features_alvo, referencia_features, referencia_labels, k=3):
    """Compara as features da imagem alvo com as de referência e retorna a classificação"""
    features_alvo = np.array(features_alvo).reshape(1, -1)
    referencia_features = np.array(referencia_features)
    
    similaridades = cosine_similarity(features_alvo, referencia_features)[0]
    indices_mais_similares = np.argsort(similaridades)[::-1][:k]
    
    classificacoes_similares = [referencia_labels[i] for i in indices_mais_similares]
    
    nao_moedas_count = sum(1 for c in classificacoes_similares if c == "não-moeda")
    
    if nao_moedas_count > k // 2:
        return "não-moeda", similaridades[0]
    
    contagem = Counter(classificacoes_similares)
    
    if "não-moeda" in contagem and contagem["não-moeda"] <= k // 2:
        del contagem["não-moeda"]
    
    if contagem:
        classificacao = contagem.most_common(1)[0][0]
    else:
        classificacao = classificacoes_similares[0] if classificacoes_similares else "não-moeda"
    
    return classificacao, similaridades[0]

def classificar_imagem(caminho_imagem, referencia_features, referencia_labels):
    """Classifica uma única imagem comparando com as referências"""
    img = cv2.imread(caminho_imagem)
    
    if img is None:
        return None, "Erro ao carregar imagem"
    
    features, gray, thresh, contorno = extrair_features_imagem(img)
    
    if features is None:
        return None, "Não foi possível extrair features da imagem"
    
    classificacao, confianca = comparar_com_referencias(features, referencia_features, referencia_labels)
    
    return {
        'classificacao': classificacao,
        'confianca': confianca,
        'features': features,
        'area': features[0],
        'gray': gray,
        'thresh': thresh,
        'contorno': contorno,
        'img': img
    }

# ============================================================
# CLASSIFICAR TODAS AS IMAGENS
# ============================================================

def classificar_multiplas_imagens():
    """Classifica todas as imagens da pasta e salva os resultados"""
    
    # Criar pasta de saída
    criar_pasta_saida()
    
    # Carrega as imagens de referência
    referencia_features, referencia_labels, referencia_nomes = carregar_imagens_referencia()
    
    if len(referencia_features) == 0:
        print(" Nenhuma imagem de referência encontrada.")
        return
    
    # Lista todas as imagens na pasta
    arquivos = [f for f in os.listdir(DATASET_PATH) 
                if os.path.isfile(os.path.join(DATASET_PATH, f)) 
                and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"{'='*80}")
    print(f"CLASSIFICANDO {len(arquivos)} IMAGENS")
    print(f"{'='*80}\n")
    
    resultados = []
    acertos = 0
    total_classificadas = 0
    
    for nome_img in sorted(arquivos):
        caminho_img = os.path.join(DATASET_PATH, nome_img)
        resultado = classificar_imagem(caminho_img, referencia_features, referencia_labels)
        
        if resultado and 'classificacao' in resultado:
            classificacao_obtida = resultado['classificacao']
            area = resultado['area']
            confianca = resultado['confianca']
            
            # Salvar imagem combinada única com todas as informações
            salvar_imagem_combinada(
                nome_img, 
                resultado['img'], 
                resultado['gray'], 
                resultado['thresh'], 
                resultado['contorno'],
                classificacao_obtida,
                confianca,
                area
            )
            
            # Verifica se a imagem está nas referências
            classificacao_esperada = REFERENCE_CLASSIFICATIONS.get(nome_img)
            
            if classificacao_esperada:
                total_classificadas += 1
                if classificacao_obtida == classificacao_esperada:
                    acertos += 1
                    status = "✓"
                else:
                    status = "✗"
                
                resultados.append({
                    'imagem': nome_img,
                    'esperado': classificacao_esperada,
                    'obtido': classificacao_obtida,
                    'confianca': confianca,
                    'area': area,
                    'status': status
                })
                
                print(f"{status} {nome_img:8s} | Esperado: {classificacao_esperada:12s} | Obtido: {classificacao_obtida:12s} | Área: {area:8.0f} | Conf: {confianca:.3f}")
            else:
                resultados.append({
                    'imagem': nome_img,
                    'esperado': 'NOVA',
                    'obtido': classificacao_obtida,
                    'confianca': confianca,
                    'area': area,
                    'status': '?'
                })
                print(f"? {nome_img:8s} | NOVA IMAGEM       | Obtido: {classificacao_obtida:12s} | Área: {area:8.0f} | Conf: {confianca:.3f}")
    
    # Calcular acurácia
    acuracia = (acertos / total_classificadas * 100) if total_classificadas > 0 else 0
    
    print(f"\n{'='*80}")
    print(f"RESUMO DA CLASSIFICAÇÃO")
    print(f"{'='*80}")
    
    if total_classificadas > 0:
        print(f" Total de imagens classificadas: {total_classificadas}")
        print(f" Acertos: {acertos}")
        print(f" Acurácia: {acuracia:.2f}%")
    
    # Estatísticas por tipo
    moedas_count = sum(1 for r in resultados if r['obtido'] != "não-moeda")
    nao_moedas_count = sum(1 for r in resultados if r['obtido'] == "não-moeda")
    
    print(f"\n Distribuição das classificações:")
    print(f"   Moedas: {moedas_count} imagens")
    print(f"   Não-moedas: {nao_moedas_count} imagens")
    
    # Contagem por valor de moeda
    valores_moedas = {}
    for r in resultados:
        if r['obtido'] != "não-moeda":
            valores_moedas[r['obtido']] = valores_moedas.get(r['obtido'], 0) + 1
    
    if valores_moedas:
        print(f"\n Detalhamento das moedas:")
        for valor, quantidade in sorted(valores_moedas.items()):
            print(f"   {valor}: {quantidade} imagem(ns)")
    
    # Mostrar erros se houver
    erros = [r for r in resultados if r.get('status') == '✗']
    if erros:
        print(f"\n  CLASSIFICAÇÕES INCORRETAS:")
        for erro in erros:
            print(f"   {erro['imagem']}: Esperado '{erro['esperado']}' mas obteve '{erro['obtido']}'")
    
    print(f"\n Todas as imagens combinadas foram salvas em: {OUTPUT_PATH}")
    print(f" Cada arquivo tem o formato: [nome_imagem]_RESULTADO_COMPLETO.png")

# ============================================================
# FUNÇÃO PARA CLASSIFICAR UMA ÚNICA IMAGEM COM VISUALIZAÇÃO
# ============================================================

def classificar_imagem_unica():
    """Classifica uma única imagem escolhida pelo usuário com visualização"""
    
    # Criar pasta de saída
    criar_pasta_saida()
    
    # Carrega as imagens de referência
    print("Carregando imagens de referência...")
    referencia_features, referencia_labels, referencia_nomes = carregar_imagens_referencia()
    
    if len(referencia_features) == 0:
        print(" Nenhuma imagem de referência encontrada.")
        return
    
    # Lista todas as imagens na pasta
    arquivos = [f for f in os.listdir(DATASET_PATH) 
                if os.path.isfile(os.path.join(DATASET_PATH, f)) 
                and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not arquivos:
        print("Nenhuma imagem encontrada na pasta 'moedas_imagens'.")
        return
    
    print("\n=== IMAGENS DISPONÍVEIS ===")
    for idx, nome in enumerate(arquivos):
        print(f"{idx+1}: {nome}")
    
    try:
        escolha = int(input("\nEscolha o número da imagem para classificar: "))
        if escolha < 1 or escolha > len(arquivos):
            print("Escolha inválida.")
            return
    except ValueError:
        print("Entrada inválida.")
        return
    
    caminho_img = os.path.join(DATASET_PATH, arquivos[escolha-1])
    nome_img = arquivos[escolha-1]
    
    print(f"\n--- CLASSIFICANDO: {nome_img} ---")
    
    # Classifica a imagem
    resultado = classificar_imagem(caminho_img, referencia_features, referencia_labels)
    
    if resultado is None or 'classificacao' not in resultado:
        print("Erro ao classificar a imagem.")
        return
    
    # Salvar imagem combinada
    salvar_imagem_combinada(
        nome_img,
        resultado['img'],
        resultado['gray'],
        resultado['thresh'],
        resultado['contorno'],
        resultado['classificacao'],
        resultado['confianca'],
        resultado['area']
    )
    
    # Exibe resultados
    print(f"\n=== RESULTADO DA CLASSIFICAÇÃO ===")
    print(f"Imagem: {nome_img}")
    
    if resultado['classificacao'] == "não-moeda":
        print(f"Classificação:  NÃO É MOEDA")
    else:
        print(f"Classificação:  MOEDA - {resultado['classificacao']}")
    
    print(f"Confiança: {resultado['confianca']:.4f}")
    print(f"Área do objeto: {resultado['area']:.2f} pixels")
    print(f"\n Imagem combinada salva em: {OUTPUT_PATH}")
    
    # Carregar e mostrar a imagem combinada
    nome_base = os.path.splitext(nome_img)[0]
    caminho_imagem_combinada = os.path.join(OUTPUT_PATH, f"{nome_base}_RESULTADO_COMPLETO.png")
    imagem_combinada = cv2.imread(caminho_imagem_combinada)
    
    # Redimensionar para visualização se necessário
    altura, largura = imagem_combinada.shape[:2]
    if altura > 1000:
        escala = 1000 / altura
        nova_largura = int(largura * escala)
        imagem_combinada = cv2.resize(imagem_combinada, (nova_largura, 1000))
    
    cv2.imshow("RESULTADO COMPLETO - Todas as etapas do processamento", imagem_combinada)
    print("\nPressione qualquer tecla para fechar a janela...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ============================================================
# FUNÇÃO PRINCIPAL COM MENU
# ============================================================

def main():
    print("\n" + "="*60)
    print("SISTEMA DE CLASSIFICAÇÃO DE MOEDAS")
    print("="*60)
    print("\nEste sistema classifica imagens de moedas brasileiras")
    print("usando como referência as imagens da pasta 'moedas_imagens'")
    print(f"\n Os resultados serão salvos como imagens combinadas em: {OUTPUT_PATH}")
    print(" Cada imagem combinada contém:")
    print("  - Foto original")
    print("  - Escala de cinza")
    print("  - Binarização (OTSU)")
    print("  - Detecção de contorno")
    print("  - Resultado da classificação com confiança e área\n")
    
    while True:
        print("\n" + "-"*40)
        print("MENU PRINCIPAL")
        print("-"*40)
        print("1 - Classificar todas as imagens (modo automático)")
        print("2 - Classificar uma imagem específica (com visualização)")
        print("3 - Sair")
        
        opcao = input("\nEscolha uma opção (1, 2 ou 3): ")
        
        if opcao == "1":
            classificar_multiplas_imagens()
            input("\nPressione Enter para continuar...")
        elif opcao == "2":
            classificar_imagem_unica()
        elif opcao == "3":
            print("\n Programa finalizado. Até mais!")
            break
        else:
            print("\n Opção inválida! Tente novamente.")

# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

if __name__ == "__main__":
    main()