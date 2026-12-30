// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js?v=ff81ad46d6cf';
import {Vault} from './vault_policy.js?v=ff81ad46d6cf';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
