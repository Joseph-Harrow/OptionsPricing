from dataclasses import dataclass

@dataclass(frozen=True)
class EuropeanOption:
    """This class describes a European option, with strike, expiry and option type."""
    strike: float
    expiry: float
    option_type: str

    def __post_init__(self):
        if self.option_type!="call" and self.option_type!="put":
            print("Option type must be 'call' or 'put'. Defaulting to 'call'.")
            super().__setattr__('option_type', 'call')
        if self.strike<=0:
            raise ValueError("Strike must be greater than zero.")
        if self.expiry<0:
            raise ValueError("Expiry must not be below zero.")
        

