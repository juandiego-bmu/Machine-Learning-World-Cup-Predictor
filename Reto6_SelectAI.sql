-- Reto 6 - Oracle Generative AI en OCI: Select AI + APEX
--
-- Entregables (nivel 6, max 90 puntos):
--   - Capturas de la interfaz de chat en APEX
--   - Video demo 3-5 minutos
--   - Documento de configuracion (Reto6_Documento_Configuracion.md)
--   - 5 pares pregunta/respuesta de ejemplo
--
-- No incluir credenciales reales. Reemplazar <...> con tus datos.


-- Paso 1: Dar permisos al usuario WORLDCUP (ejecutar como ADMIN)

GRANT EXECUTE ON DBMS_CLOUD TO WORLDCUP;
GRANT EXECUTE ON DBMS_CLOUD_AI TO WORLDCUP;


-- Paso 2: Crear credenciales OCI (ejecutar como WORLDCUP)
-- La private key hay que pegarla con CHR(10) para los saltos de linea,
-- porque si se pega directamente en el editor web se corrompe.

BEGIN
  DBMS_CLOUD.CREATE_CREDENTIAL(
    credential_name => 'OCI_GENAI_CRED',
    user_ocid       => '<TU_USER_OCID>',
    tenancy_ocid    => '<TU_TENANCY_OCID>',
    private_key     => '-----BEGIN PRIVATE KEY-----' || CHR(10) ||
'<LINEA1>' || CHR(10) ||
'<LINEA2>' || CHR(10) ||
'...' || CHR(10) ||
'-----END PRIVATE KEY-----',
    fingerprint     => '<TU_FINGERPRINT>'
  );
END;
/


-- Paso 3: Comentar tablas y columnas (ejecutar como WORLDCUP)
-- Esto le da contexto al modelo para que genere mejor SQL.

COMMENT ON TABLE MATCH_RESULTS IS 'International football match results since 1872. Each row is one match with home/away teams and scores.';
COMMENT ON TABLE GOALSCORERS IS 'International football goalscorers. Each row is one goal scored in a match.';
COMMENT ON TABLE SHOOTOUTS IS 'Penalty shootout results in international football.';
COMMENT ON TABLE WC2026_VENUES IS 'FIFA World Cup 2026 host venues with geographic information.';

COMMENT ON COLUMN MATCH_RESULTS.DATE_RW IS 'Date when the match was played';
COMMENT ON COLUMN MATCH_RESULTS.HOME_TEAM IS 'Name of the home team';
COMMENT ON COLUMN MATCH_RESULTS.AWAY_TEAM IS 'Name of the away team';
COMMENT ON COLUMN MATCH_RESULTS.HOME_SCORE IS 'Goals scored by the home team';
COMMENT ON COLUMN MATCH_RESULTS.AWAY_SCORE IS 'Goals scored by the away team';
COMMENT ON COLUMN MATCH_RESULTS.TOURNAMENT IS 'Name of the tournament (e.g. FIFA World Cup, Friendly)';
COMMENT ON COLUMN MATCH_RESULTS.CITY IS 'City where the match was played';
COMMENT ON COLUMN MATCH_RESULTS.COUNTRY IS 'Country where the match was played';
COMMENT ON COLUMN MATCH_RESULTS.NEUTRAL IS 'Whether the match was played at a neutral venue (TRUE/FALSE)';

COMMENT ON COLUMN GOALSCORERS.DATE_RW IS 'Date of the match';
COMMENT ON COLUMN GOALSCORERS.HOME_TEAM IS 'Home team in the match';
COMMENT ON COLUMN GOALSCORERS.AWAY_TEAM IS 'Away team in the match';
COMMENT ON COLUMN GOALSCORERS.TEAM IS 'Team the goalscorer plays for';
COMMENT ON COLUMN GOALSCORERS.SCORER IS 'Name of the player who scored';
COMMENT ON COLUMN GOALSCORERS.MINUTE IS 'Minute when the goal was scored';
COMMENT ON COLUMN GOALSCORERS.OWN_GOAL IS 'Whether it was an own goal (TRUE/FALSE)';
COMMENT ON COLUMN GOALSCORERS.PENALTY IS 'Whether it was a penalty goal (TRUE/FALSE)';

COMMENT ON COLUMN SHOOTOUTS.DATE_RW IS 'Date of the match';
COMMENT ON COLUMN SHOOTOUTS.HOME_TEAM IS 'Home team';
COMMENT ON COLUMN SHOOTOUTS.AWAY_TEAM IS 'Away team';
COMMENT ON COLUMN SHOOTOUTS.WINNER IS 'Team that won the penalty shootout';
COMMENT ON COLUMN SHOOTOUTS.FIRST_SHOOTER IS 'Team that shot first in the shootout';

COMMENT ON COLUMN WC2026_VENUES.VENUE_NAME IS 'Name of the stadium';
COMMENT ON COLUMN WC2026_VENUES.CITY IS 'City where the stadium is located';
COMMENT ON COLUMN WC2026_VENUES.COUNTRY IS 'Country (USA, Mexico, or Canada)';
COMMENT ON COLUMN WC2026_VENUES.LATITUDE IS 'Geographic latitude of the venue';
COMMENT ON COLUMN WC2026_VENUES.LONGITUDE IS 'Geographic longitude of the venue';
COMMENT ON COLUMN WC2026_VENUES.ALTITUDE IS 'Altitude in meters above sea level';


-- Paso 4: Network ACL (ejecutar como ADMIN)
-- Sin esto WORLDCUP no puede hacer peticiones HTTP al endpoint de GenAI.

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


-- Paso 5: Crear perfil Select AI (ejecutar como WORLDCUP)
-- Ojo: hay que poner "region": "uk-london-1" porque el default es us-chicago-1
-- y si no, da error de autorizacion apuntando a la region equivocada.

BEGIN
  DBMS_CLOUD_AI.CREATE_PROFILE(
    profile_name => 'WORLDCUP_PROFILE',
    attributes   => '{
      "provider": "oci",
      "credential_name": "OCI_GENAI_CRED",
      "model": "meta.llama-3.3-70b-instruct",
      "oci_compartment_id": "<TU_TENANCY_O_COMPARTMENT_OCID>",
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


-- Paso 6: Probar Select AI - 5 preguntas de ejemplo

SELECT DBMS_CLOUD_AI.GENERATE(
  prompt       => 'how many matches has Spain played',
  profile_name => 'WORLDCUP_PROFILE',
  action       => 'showsql'
) AS generated_sql FROM DUAL;

SELECT DBMS_CLOUD_AI.GENERATE(
  prompt       => 'who is the all-time top goalscorer in international football',
  profile_name => 'WORLDCUP_PROFILE',
  action       => 'showsql'
) AS generated_sql FROM DUAL;

SELECT DBMS_CLOUD_AI.GENERATE(
  prompt       => 'which team has won the most FIFA World Cup matches',
  profile_name => 'WORLDCUP_PROFILE',
  action       => 'showsql'
) AS generated_sql FROM DUAL;

SELECT DBMS_CLOUD_AI.GENERATE(
  prompt       => 'show all world cup 2026 venue names and their countries',
  profile_name => 'WORLDCUP_PROFILE',
  action       => 'showsql'
) AS generated_sql FROM DUAL;

SELECT DBMS_CLOUD_AI.GENERATE(
  prompt       => 'which teams have won the most penalty shootouts',
  profile_name => 'WORLDCUP_PROFILE',
  action       => 'showsql'
) AS generated_sql FROM DUAL;


-- Integracion en APEX
-- En la pagina "AI Football Assistant" (Classic Report):
-- Source Type: Function Body returning SQL Query
--
--   BEGIN
--     IF :P6_PROMPT IS NOT NULL THEN
--       RETURN DBMS_CLOUD_AI.GENERATE(:P6_PROMPT,
--                                     profile_name => 'WORLDCUP_PROFILE');
--     END IF;
--   END;
--
-- No usar DBMS_CLOUD_AI.SET_PROFILE en APEX: da insufficient privileges.
-- Pasar profile_name directamente en GENERATE y funciona bien.


-- Depuracion

SELECT credential_name, owner, enabled FROM all_credentials;

-- Si hay que borrar y recrear:
-- BEGIN DBMS_CLOUD_AI.DROP_PROFILE('WORLDCUP_PROFILE'); END;
-- /
-- BEGIN DBMS_CLOUD.DROP_CREDENTIAL('OCI_GENAI_CRED'); END;
-- /
