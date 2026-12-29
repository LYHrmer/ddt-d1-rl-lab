// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js?v=e4db45e6615e';
import {Vault} from './vault_policy.js?v=e4db45e6615e';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
