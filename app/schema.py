from pydantic import BaseModel, Field

class InequalityInput(BaseModel):
    continent: str
    hemisphere: str
    human_development: str
    region: str
    hdi_rank: float = Field(gt=0)
    inequality_2015: float = Field(ge=0, le=100)
    inequality_2016: float = Field(ge=0, le=100)
    inequality_2017: float = Field(ge=0, le=100)
    inequality_2018: float = Field(ge=0, le=100)
    inequality_2019: float = Field(ge=0, le=100)
    inequality_2020: float = Field(ge=0, le=100)