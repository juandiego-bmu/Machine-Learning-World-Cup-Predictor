# Documento de Configuracion - Reto 6: Oracle Generative AI en OCI

## Como funciona

El usuario escribe una pregunta en lenguaje natural en APEX, APEX la pasa a DBMS_CLOUD_AI.GENERATE, y el modelo de Meta Llama 3.3 70B Instruct (corriendo en OCI Generative AI, region uk-london-1) la convierte en SQL. Ese SQL se ejecuta sobre las tablas WORLDCUP y los resultados aparecen en un Classic Report. Todo automatico.

## Que se ha usado

- Oracle Autonomous Database en UK South (London), tier Always Free
- OCI Generative AI con el modelo Meta Llama 3.3 70B Instruct
- Oracle APEX 24.2.15, que viene integrado en la ADB
- El paquete DBMS_CLOUD_AI (Select AI) para la conversion de lenguaje natural a SQL
- Autenticacion con API Key (par de claves RSA) via DBMS_CLOUD.CREATE_CREDENTIAL

## Pasos de configuracion

### 1. Generar API Key en OCI Console

En OCI Console > Identity & Security > Domains > My profile > Tokens and keys, se genera un par de claves RSA. Hay que guardar la clave privada (.pem) y copiar la Configuration File Preview, que trae el user OCID, tenancy OCID, fingerprint y region.

### 2. Permisos al usuario WORLDCUP (como ADMIN)

```sql
GRANT EXECUTE ON DBMS_CLOUD TO WORLDCUP;
GRANT EXECUTE ON DBMS_CLOUD_AI TO WORLDCUP;
```

### 3. Network ACL (como ADMIN)

Para que WORLDCUP pueda hacer peticiones HTTP al endpoint de GenAI:

```sql
BEGIN
  DBMS_NETWORK_ACL_ADMIN.APPEND_HOST_ACE(
    host => 'inference.generativeai.uk-london-1.oci.oraclecloud.com',
    ace  => xs$ace_type(
      privilege_list => xs$name_list('http'),
      principal_name => 'WORLDCUP',
      principal_type => xs_acl.ptype_db
    )
  );
END;
/
```

### 4. Crear credencial OCI (como WORLDCUP)

Se usa DBMS_CLOUD.CREATE_CREDENTIAL con los datos del API Key: user_ocid, tenancy_ocid, fingerprint y la private key.

Un detalle que costo descubrir: la private key hay que pegarla usando CHR(10) para los saltos de linea. Si se pega directamente en el editor web de Database Actions, los saltos de linea se corrompen y despues da un error de "buffer de cadenas de caracteres demasiado pequeno" al intentar usar la credencial. Concatenando cada linea del .pem con CHR(10) se soluciona.

### 5. Comentarios en tablas y columnas (como WORLDCUP)

Se documentaron las 4 tablas y todas sus columnas con COMMENT ON TABLE y COMMENT ON COLUMN. Mariano lo menciona en el video como opcional, pero en la practica mejora bastante la calidad del SQL generado. Sin los comentarios, el modelo a veces confundia columnas con nombres parecidos entre tablas.

Las tablas: MATCH_RESULTS (partidos desde 1872), GOALSCORERS (goleadores), SHOOTOUTS (tandas de penaltis) y WC2026_VENUES (sedes del Mundial 2026).

### 6. Crear perfil Select AI (como WORLDCUP)

```sql
BEGIN
  DBMS_CLOUD_AI.CREATE_PROFILE(
    profile_name => 'WORLDCUP_PROFILE',
    attributes   => '{
      "provider": "oci",
      "credential_name": "OCI_GENAI_CRED",
      "model": "meta.llama-3.3-70b-instruct",
      "oci_compartment_id": "<TENANCY_OCID>",
      "region": "uk-london-1",
      "temperature": 0.2,
      "object_list": [
        {"owner": "WORLDCUP", "name": "MATCH_RESULTS"},
        {"owner": "WORLDCUP", "name": "GOALSCORERS"},
        {"owner": "WORLDCUP", "name": "SHOOTOUTS"},
        {"owner": "WORLDCUP", "name": "WC2026_VENUES"}
      ]
    }'
  );
END;
/
```

Ojo con el atributo `"region"`: por defecto usa us-chicago-1, y si la ADB esta en Londres hay que ponerlo explicitamente a `uk-london-1`. Si no, da un error de autorizacion apuntando a la region equivocada. Esto no viene claro en la documentacion y costo encontrarlo.

La temperatura a 0.2 hace que las respuestas sean mas consistentes entre ejecuciones.

### 7. IAM Policy (en OCI Console)

Se creo genai-policy en el root compartment:

```
allow any-user to manage generative-ai-family in tenancy
allow any-user to manage generative-ai-chat in tenancy
```

### 8. Integracion en APEX

Se creo la pagina "AI Football Assistant" (pagina 6) con un Textarea (P6_PROMPT) para la pregunta, un boton Submit, y un Classic Report debajo que muestra los resultados.

El source del Classic Report es un Function Body returning SQL Query:

```sql
BEGIN
  IF :P6_PROMPT IS NOT NULL THEN
    RETURN DBMS_CLOUD_AI.GENERATE(:P6_PROMPT,
                                  profile_name => 'WORLDCUP_PROFILE');
  END IF;
END;
```

Hay que activar Generic Column Names y poner Column Count = 20, porque como el SQL lo genera el modelo, no sabemos cuantas columnas va a devolver cada consulta.

Un problema que dio bastante guerra: en APEX, llamar a DBMS_CLOUD_AI.SET_PROFILE() siempre daba "insufficient privileges", por mas GRANTs que se dieran. La solucion fue no usar SET_PROFILE y en su lugar pasar profile_name directamente en GENERATE. Asi funciona sin problemas.

## 5 preguntas de ejemplo y respuestas

**Q1:** how many matches has Spain played
**R:** 779 partidos

**Q2:** who is the all-time top goalscorer in international football
**R:** Cristiano Ronaldo

**Q3:** which team has won the most FIFA World Cup matches
**R:** Brazil con 678 victorias

**Q4:** show all world cup 2026 venue names and their countries
**R:** 16 sedes (AT&T Stadium, Arrowhead Stadium, BC Place, BMO Field, Estadio Akron, Estadio Azteca, Estadio BBVA, Hard Rock Stadium, Levi's Stadium, Lincoln Financial Field, Lumen Field, Mercedes-Benz Stadium, MetLife Stadium, NRG Stadium, Rose Bowl, entre otras)

**Q5:** how many penalty shootouts have been recorded
**R:** 665 tandas de penaltis registradas

## Seguridad

Las credenciales (API keys, private keys, fingerprints) no se incluyen en este documento ni en las capturas. Las contrasenas de la BD tampoco aparecen en capturas ni en el video. Los OCIDs se han omitido.
