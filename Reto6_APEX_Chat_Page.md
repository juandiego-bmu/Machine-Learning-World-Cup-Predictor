# Reto 6 - Crear Pagina AI Football Assistant en APEX

## Instrucciones paso a paso

Estas instrucciones crean la pagina "AI Football Assistant" dentro de tu app
"World Cup 2026 Analytics" siguiendo exactamente el metodo del video
(Classic Report con Function Body returning SQL Query).

### 1. Crear la pagina en blanco

1. Abre tu app en **App Builder**
2. Click en **Create Page**
3. Selecciona **Blank Page**
4. Nombre: `AI Football Assistant`
5. Icono: `fa-futbol-o` (o `fa-comments`)
6. Incluir en navegacion: **Si**
7. Click **Create Page**

### 2. Crear el campo de texto (Page Item - Textarea)

1. En Page Designer, click derecho en **Body** > **Create Page Item**
2. Name: `P<N>_PROMPT` (donde N = numero de tu pagina, ej: `P7_PROMPT`)
3. Type: **Textarea**
4. Label: `Escribe tu pregunta en lenguaje natural`
5. En Appearance > Height: 3 lineas
6. Placeholder: `Ej: How many matches has Spain played?`

> **IMPORTANTE:** Usar exactamente el nombre `P<N>_PROMPT` ya que se referencia en el Classic Report. Si cambias el nombre aqui, cambialo tambien en el source del report.

### 3. Crear el boton Submit

1. Click derecho en **Body** > **Create Button**
2. Button Name: `SUBMIT`
3. Label: `Submit`
4. Position: **Next** (al lado del textarea)
5. Action: **Submit Page**

### 4. Crear la region Classic Report (la parte clave)

1. Click derecho en **Body** > **Create Region** (debajo del textarea y boton)
2. Titulo: `AI Football Assistant`
3. Tipo de region: **Classic Report**

#### Configurar el Source:

4. En la parte derecha (propiedades de la region), ir a **Source**:
   - Type: **Function Body returning SQL Query**
   - PL/SQL Function Body:

```sql
RETURN 'SELECT DBMS_CLOUD_AI.GENERATE(prompt => ''' || REPLACE(:P<N>_PROMPT, '''', '''''') || ''', profile_name => ''WORLDCUP_PROFILE'', action => ''showsql'') AS RESULT FROM DUAL';
```

(Reemplaza `<N>` con el numero real de tu pagina, ej: P7_PROMPT)

   - Page Items to Submit: `P<N>_PROMPT`

#### Configurar Generic Columns:

5. En **Source** (misma seccion):
   - **Generic Column Names**: **Yes** (activar)
   - **Generic Column Count**: `20`

#### Configurar Attributes:

6. Ir a la pestana **Attributes** de la region:
   - Type: **Use Column Names** (o Column Names)

### 5. Guardar y ejecutar

1. Click **Save**
2. Click **Run Page** (boton play verde)
3. Escribe una pregunta en el textarea
4. Click **Submit**
5. Los resultados apareceran en la tabla del Classic Report

## 5 Preguntas de ejemplo para la demo

Usa estas preguntas en el video y capturas:

1. `How many matches has Spain played?`
2. `Who is the all-time top goalscorer in international football?`
3. `Which team has won the most FIFA World Cup matches?`
4. `Show all World Cup 2026 venues with their cities and countries`
5. `How many penalty goals have been scored in FIFA World Cup matches?`

## Guion para el video demo (3-5 minutos)

1. **(0:00 - 0:30)** Presentacion: "World Cup 2026 Analytics - AI Football Assistant"
2. **(0:30 - 1:00)** Mostrar brevemente la configuracion en Database Actions: credencial creada, perfil AI activo
3. **(1:00 - 1:30)** Abrir la app APEX y navegar a la pagina AI Football Assistant
4. **(1:30 - 3:30)** Hacer las 5 preguntas de ejemplo una por una, mostrando los resultados en el Classic Report
5. **(3:30 - 4:30)** Mostrar SELECT AI SHOWSQL en Database Actions para ver el SQL generado
6. **(4:30 - 5:00)** Cierre: resumen de lo logrado

## Seguridad - IMPORTANTE

En capturas y video NO deben aparecer:
- Contrasenas de la BD
- Contenido del wallet
- API keys / Private keys / Fingerprints
- OCIDs completos
- Connection strings con credenciales
