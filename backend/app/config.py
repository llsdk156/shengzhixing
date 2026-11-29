from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
AVATAR_CACHE_DIR = DATA_DIR / "avatars"
AUDIO_CACHE_DIR = DATA_DIR / "audio"

for _d in (DATA_DIR, UPLOAD_DIR, AVATAR_CACHE_DIR, AUDIO_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    database_url: str = f"sqlite:///{(DATA_DIR / 'shengzhixing.db').as_posix()}"

    # LLM
    llm_api_base: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"

    # 3D Avatar Generation
    avaturn_api_key: str = ""
    avaturn_subdomain: str = ""
    tripo3d_api_key: str = ""
    hunyuan3d_endpoint: str = ""

    # ASR / TTS
    asr_provider: str = "local_sensevoice"
    aliyun_asr_appkey: str = ""
    aliyun_asr_token: str = ""
    iflytek_app_id: str = ""
    iflytek_api_key: str = ""
    iflytek_api_secret: str = ""

    # Moderation
    moderation_provider: str = "local_dfa"
    aliyun_green_access_key_id: str = ""
    aliyun_green_access_key_secret: str = ""
    tencent_tms_secret_id: str = ""
    tencent_tms_secret_key: str = ""


settings = Settings()
